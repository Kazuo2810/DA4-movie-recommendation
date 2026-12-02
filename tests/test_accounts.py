import time

import jwt
from fastapi.testclient import TestClient

from app import main, auth, model_api


class Catalog:
    movie_to_idx = {42: 0, 43: 1, 44: 2, 45: 3, 46: 4, 47: 5}

    def movie_details(self, movie_id):
        return {"movieId": movie_id}

    def recommend_for_movie(self, movie_id, limit):
        return [self.movie_details(movie_id)]


def test_shared_login(monkeypatch):
    monkeypatch.setenv("AUTH_SERVICE_URL", "https://idp.example")
    monkeypatch.setenv("IDP_ISSUER", "https://idp.example")
    monkeypatch.setenv("JWT_SECRET", "test-signing-key-for-da4-only-42")
    monkeypatch.setenv("OAUTH_CLIENT_SECRET", "test-client-secret")
    monkeypatch.setenv("OAUTH_CLIENT_ID", "da4-web")

    class SharedAuth:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json, headers):
            assert url == "https://idp.example/api/auth/login"
            assert headers == {"X-Client-ID": "da4-web", "X-Client-Secret": "test-client-secret"}
            assert json == {"username": "alice", "password": "test-password"}
            now = int(time.time())
            token = jwt.encode({"iss": "https://idp.example", "sub": "alice",
                                "aud": "da4-web", "client_id": "da4-web",
                                "scope": ["da4:access"], "iat": now, "exp": now + 120},
                               "test-signing-key-for-da4-only-42", algorithm="HS256")
            return auth.httpx.Response(200, json={"access_token": token})

    monkeypatch.setattr(auth.httpx, "AsyncClient", SharedAuth)
    client = TestClient(main.app, base_url="https://da4.example")
    response = client.post("/api/auth/login", headers={"X-DA4-Request": "1"},
                           json={"username": "alice", "password": "test-password"})
    assert response.status_code == 200
    assert "httponly" in response.headers["set-cookie"].lower()
    assert client.get("/api/auth/me").json()["user"]["id"] == "alice"


def test_favorites_account_isolation(monkeypatch):
    secret = "test-signing-key-for-da4-only-42"
    issuer = "https://idp.example"
    monkeypatch.setenv("DA4_DATABASE_URL", "postgresql://example/test")
    monkeypatch.setenv("JWT_SECRET", secret)
    monkeypatch.setenv("IDP_ISSUER", issuer)
    monkeypatch.setenv("OAUTH_CLIENT_ID", "da4-web")
    catalog = Catalog()
    monkeypatch.setattr(main, "recommender", catalog)
    monkeypatch.setattr(model_api, "get_model", lambda: catalog)
    rows = set()
    monkeypatch.setattr(main.favorites, "list_ids", lambda sub: sorted(mid for user, mid in rows if user == sub))
    def add(sub, movie_id):
        if (sub, movie_id) not in rows and sum(user == sub for user, _ in rows) >= 5:
            raise main.favorites.FavoritesFull
        rows.add((sub, movie_id))

    monkeypatch.setattr(main.favorites, "add", add)
    monkeypatch.setattr(main.favorites, "remove", lambda sub, mid: rows.discard((sub, mid)))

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
    assert alice.get("/api/recommend/movie/42").json()["items"] == [{"movieId": 42}]
