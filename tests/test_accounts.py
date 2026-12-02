import base64
import hashlib
import time
import jwt
from fastapi.testclient import TestClient
from app import main, auth


def test_oauth_login_redirect_uses_s256(monkeypatch):
    monkeypatch.setenv("AUTH_SERVICE_URL", "https://idp.example")
    monkeypatch.setenv("OAUTH_CLIENT_ID", "da4-web")
    monkeypatch.setenv("OAUTH_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("OAUTH_REQUIRED_SCOPE", "da4:access")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://da4.example")
    monkeypatch.setenv("COOKIE_SECURE", "0")
    response = TestClient(main.app).get("/oauth/login", follow_redirects=False)
    assert response.status_code == 303
    assert "/oauth/authorize?" in response.headers["location"]
    assert "code_challenge_method=S256" in response.headers["location"]
    assert "da4_oauth_verifier" in response.headers["set-cookie"]


def test_oauth_callback_rejects_invalid_state(monkeypatch):
    monkeypatch.setenv("AUTH_SERVICE_URL", "https://idp.example")
    monkeypatch.setenv("OAUTH_CLIENT_ID", "da4-web")
    monkeypatch.setenv("OAUTH_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("OAUTH_REQUIRED_SCOPE", "da4:access")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://da4.example")
    response = TestClient(main.app).get("/oauth/callback?code=abc&state=wrong")
    assert response.status_code == 400


def test_shared_introspection_and_favorites_account_isolation(monkeypatch):
    secret = "test-signing-key-for-da4-only-42"
    issuer = "https://idp.example"
    monkeypatch.setenv("DA4_DATABASE_URL", "postgresql://example/test")
    monkeypatch.setenv("AUTH_SERVICE_URL", issuer)
    monkeypatch.setenv("IDP_ISSUER", issuer)
    monkeypatch.setenv("OAUTH_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("OAUTH_CLIENT_ID", "da4-web")
    monkeypatch.setenv("OAUTH_REQUIRED_SCOPE", "da4:access")
    monkeypatch.setenv("COOKIE_SECURE", "0")
    catalog = type("Catalog", (), {
        "movie_to_idx": {42: 0, 43: 1, 44: 2, 45: 3, 46: 4, 47: 5},
        "movie_details": lambda self, mid: {"movieId": mid},
        "recommend_for_movie": lambda self, mid, limit: [{"movieId": mid}],
    })()
    monkeypatch.setattr(main, "recommender", catalog)
    monkeypatch.setattr(main, "favorites", main.favorites)
    rows = set()
    monkeypatch.setattr(main.favorites, "list_ids", lambda sub: sorted(mid for user, mid in rows if user == sub))
    def add(sub, movie_id):
        if (sub, movie_id) not in rows and sum(user == sub for user, _ in rows) >= 5:
            raise main.favorites.FavoritesFull
        rows.add((sub, movie_id))
    monkeypatch.setattr(main.favorites, "add", add)
    monkeypatch.setattr(main.favorites, "remove", lambda sub, mid: rows.discard((sub, mid)))

    class FakeResponse:
        status_code = 200
        is_success = True
        def __init__(self, data): self.data = data
        def json(self): return self.data

    class FakeClient:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, url, json, headers):
            assert url == issuer + "/api/auth/introspect"
            assert headers["X-Client-ID"] == "da4-web"
            claims = jwt.decode(json["token"], secret, algorithms=["HS256"], issuer=issuer, options={"verify_aud": False})
            active = claims.get("client_id") == "da4-web" and "da4:access" in claims.get("scope", [])
            return FakeResponse({
                "active": active, "sub": claims["sub"], "name": claims["sub"],
                "client_id": claims.get("client_id"), "scope": claims.get("scope", [])
            })
    monkeypatch.setattr(auth.httpx, "AsyncClient", FakeClient)

    def client_for(sub, audience="da4-web"):
        client = TestClient(main.app, base_url="https://da4.example")
        now = int(time.time())
        token = jwt.encode({
            "iss": issuer, "sub": sub, "aud": audience, "client_id": audience,
            "scope": ["da4:access"], "iat": now, "exp": now + 120,
        }, secret, algorithm="HS256")
        client.cookies.set(auth.COOKIE, token)
        return client

    alice, bob = client_for("alice"), client_for("bob")
    headers = {"X-DA4-Request": "1"}
    assert alice.put("/api/favorites/42").status_code == 403
    for _ in range(2):
        assert alice.put("/api/favorites/42", headers=headers).status_code == 200
    assert rows == {("alice", 42)}
    for movie_id in range(43, 47):
        assert alice.put(f"/api/favorites/{movie_id}", headers=headers).status_code == 200
    assert alice.put("/api/favorites/47", headers=headers).status_code == 409
    assert bob.get("/api/favorites").json() == {"items": []}
    assert bob.delete("/api/favorites/42", headers=headers).status_code == 200
    assert alice.get("/api/favorites").json()["items"][0] == {"movieId": 42}
    assert client_for("alice", "other-app").get("/api/favorites").status_code == 401
