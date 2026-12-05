"""DA4 OAuth 2.0 Authorization Code + PKCE client and Shared Auth session validation."""
import base64
import hashlib
import hmac
import os
import secrets
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse

router = APIRouter(prefix="/api/auth", tags=["DA4 account"])
oauth_router = APIRouter()
COOKIE = "da4_access"
STATE_COOKIE = "da4_oauth_state"
VERIFIER_COOKIE = "da4_oauth_verifier"
LOGOUT_STATE_COOKIE = "da4_logout_state"


def _settings():
    idp_url = os.getenv("AUTH_SERVICE_URL", "https://shared-auth-1cvp.onrender.com").rstrip("/")
    client_id = os.getenv("OAUTH_CLIENT_ID", "da4-web")
    client_secret = os.getenv("OAUTH_CLIENT_SECRET", "")
    scope = os.getenv("OAUTH_REQUIRED_SCOPE", "da4:access")
    public_url = os.getenv("PUBLIC_BASE_URL", "https://da4-movie-recommendation.onrender.com").rstrip("/")
    if not idp_url or not client_id or not client_secret or not scope or not public_url:
        raise HTTPException(503, "DA4 chưa được cấu hình Shared Auth.")
    return idp_url, client_id, client_secret, scope, public_url


def _secure():
    return os.getenv("COOKIE_SECURE", "1").strip().lower() in {"1", "true", "yes"}


def _cookie_options():
    return {"httponly": True, "secure": _secure(), "samesite": "lax", "path": "/"}


def browser_write(request: Request):
    if request.headers.get("X-DA4-Request") != "1":
        raise HTTPException(403, "Yêu cầu thay đổi phiên không hợp lệ.")


@oauth_router.get("/login")
def login_page():
    return RedirectResponse("/oauth/login", status_code=303)


@oauth_router.get("/oauth/login")
def oauth_login(sso: bool = False):
    idp_url, client_id, _, scope, public_url = _settings()
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(
        hashlib.sha256(verifier.encode("utf-8")).digest()
    ).rstrip(b"=").decode("ascii")
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": public_url + "/oauth/callback",
        "scope": scope,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    if sso:
        params["prompt"] = "none"
    response = RedirectResponse(idp_url + "/oauth/authorize?" + urlencode(params), status_code=303)
    if sso:
        response.set_cookie("admin_sso_probe", "1", max_age=45, secure=_secure(), samesite="lax", path="/")
    response.headers["Cache-Control"] = "no-store"
    response.set_cookie(STATE_COOKIE, state, max_age=300, **_cookie_options())
    response.set_cookie(VERIFIER_COOKIE, verifier, max_age=300, **_cookie_options())
    return response


@oauth_router.get("/oauth/callback")
async def oauth_callback(request: Request):
    idp_url, client_id, client_secret, _, public_url = _settings()
    code = request.query_params.get("code", "")
    state = request.query_params.get("state", "")
    expected_probe = request.cookies.get(STATE_COOKIE, "")
    if (request.query_params.get("error") == "login_required" and request.cookies.get("admin_sso_probe")
            and state and expected_probe and hmac.compare_digest(state, expected_probe)):
        response = RedirectResponse("/", status_code=303, headers={"Cache-Control": "no-store"})
        for cookie in (STATE_COOKIE, VERIFIER_COOKIE):
            response.delete_cookie(cookie, path="/")
        return response
    expected = request.cookies.get(STATE_COOKIE, "")
    verifier = request.cookies.get(VERIFIER_COOKIE, "")
    if not code or not state or not expected or not verifier or not hmac.compare_digest(state, expected):
        raise HTTPException(400, "OAuth callback state hoặc code không hợp lệ.")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(12, connect=4)) as client:
            result = await client.post(
                idp_url + "/oauth/token",
                data={
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": public_url + "/oauth/callback",
                    "code_verifier": verifier,
                },
                auth=(client_id, client_secret),
            )
    except httpx.RequestError:
        raise HTTPException(503, "Không thể kết nối Shared Auth.") from None
    if not result.is_success:
        raise HTTPException(401 if result.status_code == 400 else 502, "Shared Auth từ chối authorization code.")
    try:
        data = result.json()
        token = data["access_token"]
        max_age = max(60, min(int(data.get("expires_in", 3600)), 86400))
    except (ValueError, KeyError, TypeError):
        raise HTTPException(502, "Token response từ Shared Auth không hợp lệ.") from None
    response = RedirectResponse("/", status_code=303)
    response.set_cookie(COOKIE, token, max_age=max_age, **_cookie_options())
    response.delete_cookie(STATE_COOKIE, path="/", secure=_secure(), httponly=True, samesite="lax")
    response.delete_cookie(VERIFIER_COOKIE, path="/", secure=_secure(), httponly=True, samesite="lax")
    response.headers["Cache-Control"] = "no-store"
    return response


@oauth_router.get("/oauth/logout")
def oauth_logout():
    idp_url, client_id, _, _, public_url = _settings()
    state = secrets.token_urlsafe(32)
    params = {
        "client_id": client_id,
        "post_logout_redirect_uri": public_url + "/oauth/logout/callback",
        "state": state,
    }
    response = RedirectResponse(idp_url + "/oauth/logout?" + urlencode(params), status_code=303)
    response.set_cookie(LOGOUT_STATE_COOKIE, state, max_age=300, **_cookie_options())
    response.delete_cookie(COOKIE, path="/", secure=_secure(), httponly=True, samesite="lax")
    return response


@oauth_router.get("/oauth/logout/callback")
def oauth_logout_callback(request: Request):
    state = request.query_params.get("state", "")
    expected = request.cookies.get(LOGOUT_STATE_COOKIE, "")
    if not state or not expected or not hmac.compare_digest(state, expected):
        raise HTTPException(400, "Logout state không hợp lệ.")
    response = RedirectResponse("/", status_code=303)
    response.delete_cookie(LOGOUT_STATE_COOKIE, path="/", secure=_secure(), httponly=True, samesite="lax")
    response.delete_cookie(COOKIE, path="/", secure=_secure(), httponly=True, samesite="lax")
    return response


async def current_user(request: Request, response: Response):
    idp_url, client_id, client_secret, required_scope, _ = _settings()
    token = request.cookies.get(COOKIE)
    if not token:
        raise HTTPException(401, "Vui lòng đăng nhập DA4 bằng Shared Auth.")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(8, connect=3)) as client:
            result = await client.post(
                idp_url + "/api/auth/introspect",
                json={"token": token},
                headers={"X-Client-ID": client_id, "X-Client-Secret": client_secret},
            )
    except httpx.RequestError:
        raise HTTPException(503, "Shared Auth đang không phản hồi.") from None
    if not result.is_success:
        raise HTTPException(503, "Shared Auth không thể xác minh phiên DA4.")
    try:
        claims = result.json()
    except ValueError:
        raise HTTPException(502, "Shared Auth trả về dữ liệu phiên không hợp lệ.") from None
    if not isinstance(claims, dict):
        raise HTTPException(502, "Shared Auth trả về dữ liệu phiên không hợp lệ.")
    if claims.get("active") is not True:
        response.delete_cookie(COOKIE, path="/", secure=_secure(), httponly=True, samesite="lax")
        raise HTTPException(401, "Phiên DA4 đã hết hạn hoặc bị thu hồi.")
    scopes = claims.get("scope", [])
    if isinstance(scopes, str):
        scopes = scopes.split()
    if not isinstance(scopes, list) or claims.get("client_id") != client_id or required_scope not in scopes:
        raise HTTPException(403, "Tài khoản chưa được cấp quyền DA4.")
    subject = claims.get("sub")
    if not isinstance(subject, str) or not subject:
        raise HTTPException(502, "Shared Auth không trả về danh tính hợp lệ.")
    return {"id": subject, "name": claims.get("name") or claims.get("username") or "Tài khoản DA4",
            "is_admin": claims.get("is_admin") is True}


@router.get("/me")
def me(response: Response, user=Depends(current_user)):
    response.headers["Cache-Control"] = "no-store"
    return {"user": user}


@router.post("/logout", dependencies=[Depends(browser_write)])
async def logout(request: Request, response: Response):
    idp_url, client_id, client_secret, _, _ = _settings()
    token = request.cookies.get(COOKIE)
    if token:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(8, connect=3)) as client:
                result = await client.post(
                    idp_url + "/api/auth/logout-all",
                    json={"token": token},
                    headers={"X-Client-ID": client_id, "X-Client-Secret": client_secret},
                )
        except httpx.RequestError:
            raise HTTPException(503, "Không thể đăng xuất tập trung khỏi Shared Auth.") from None
        if not result.is_success:
            raise HTTPException(502, "Shared Auth chưa xác nhận đăng xuất.")
    response.delete_cookie(COOKIE, path="/", secure=_secure(), httponly=True, samesite="lax")
    return {"ok": True}
