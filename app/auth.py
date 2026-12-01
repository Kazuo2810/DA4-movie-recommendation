"""Shared Auth login and DA4 browser session."""

import os
import time

import httpx
import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/auth", tags=["DA4 account"])
COOKIE = "da4_access"


class LoginInput(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=256)


def browser_write(request: Request):
    # Cross-origin browser requests cannot set this header without CORS permission.
    if request.headers.get("X-DA4-Request") != "1":
        raise HTTPException(403, "Yêu cầu thay đổi phiên không hợp lệ.")


def claims_for(token):
    secret = os.getenv("JWT_SECRET", "")
    issuer = os.getenv("IDP_ISSUER", "").rstrip("/")
    client_id = os.getenv("OAUTH_CLIENT_ID", "da4-web")
    if not secret or not issuer:
        raise HTTPException(503, "DA4 chưa được cấu hình xác thực.")
    try:
        claims = jwt.decode(token, secret, algorithms=["HS256"], issuer=issuer,
                            audience=client_id, options={"require": [
                                "iss", "aud", "sub", "iat", "exp", "client_id", "scope"
                            ]})
    except jwt.InvalidTokenError as exc:
        raise HTTPException(401, "Phiên DA4 không hợp lệ hoặc đã hết hạn.") from exc
    scopes = claims["scope"]
    if isinstance(scopes, str):
        scopes = scopes.split()
    required_scope = os.getenv("OAUTH_REQUIRED_SCOPE", "da4:access")
    if (claims["client_id"] != client_id or not claims["sub"]
            or not isinstance(scopes, list) or required_scope not in scopes):
        raise HTTPException(403, "Tài khoản chưa được cấp quyền DA4.")
    return claims


def current_user(request: Request):
    token = request.cookies.get(COOKIE)
    if not token:
        raise HTTPException(401, "Vui lòng đăng nhập DA4.")
    claims = claims_for(token)
    return {"id": claims["sub"], "name": claims.get("name") or claims.get("username") or "Tài khoản DA4"}


@router.post("/login", dependencies=[Depends(browser_write)])
async def login(data: LoginInput, response: Response):
    url = os.getenv("AUTH_SERVICE_URL", "").rstrip("/")
    secret = os.getenv("OAUTH_CLIENT_SECRET", "")
    client_id = os.getenv("OAUTH_CLIENT_ID", "da4-web")
    if not url or not secret:
        raise HTTPException(503, "DA4 chưa được cấu hình Shared Auth.")
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            result = await client.post(url + "/api/auth/login", json=data.model_dump(),
                                       headers={"X-Client-ID": client_id, "X-Client-Secret": secret})
    except httpx.RequestError as exc:
        raise HTTPException(503, "Shared Auth đang không phản hồi.") from exc
    if result.status_code == 401:
        raise HTTPException(401, "Thông tin đăng nhập hoặc cấu hình client DA4 không hợp lệ.")
    if result.status_code != 200:
        raise HTTPException(502, "Shared Auth chưa chấp nhận yêu cầu đăng nhập DA4.")
    try:
        token = result.json()["access_token"]
        if not isinstance(token, str):
            raise ValueError
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, "Shared Auth trả về phiên không hợp lệ.") from exc
    claims = claims_for(token)
    response.set_cookie(COOKIE, token, httponly=True, samesite="lax",
                        secure=os.getenv("COOKIE_SECURE", "1") != "0",
                        max_age=max(0, int(claims["exp"] - time.time())))
    response.headers["Cache-Control"] = "no-store"
    return {"user": {"id": claims["sub"], "name": claims.get("name") or data.username}}


@router.get("/me")
def me(response: Response, user=Depends(current_user)):
    response.headers["Cache-Control"] = "no-store"
    return {"user": user}


@router.post("/logout", dependencies=[Depends(browser_write)])
def logout(response: Response):
    response.delete_cookie(COOKIE, httponly=True, samesite="lax",
                           secure=os.getenv("COOKIE_SECURE", "1") != "0")
    return {"ok": True}
