import httpx
import pytest
from fastapi.testclient import TestClient
from app import main, model_api


@pytest.fixture
def remote(monkeypatch):
    monkeypatch.setattr(main, 'MODEL_API_URL', 'https://model.example')
    monkeypatch.setenv('DA4_MODEL_API_TOKEN', 'gateway-test-token')
    def forbidden():
        raise AssertionError('Remote web must not load artifacts')
    monkeypatch.setattr(main, 'get_model', forbidden)
    with TestClient(main.app) as client:
        yield client


def upstream(monkeypatch, response=None, error=None):
    calls = []
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def aclose(self): pass
        async def request(self, method, url, **kwargs):
            calls.append((method, url, kwargs))
            if error: raise error
            return response
    monkeypatch.setattr(main.app.state, 'model_client', Client())
    return calls


@pytest.mark.parametrize('path', ['/api/stats', '/api/popular', '/api/search?q=Toy',
                                  '/api/catalog/options', '/api/catalog',
                                  '/api/recommend/movie/42', '/api/recommend/user/1', '/api/recommend/compare/42'])
def test_all_model_reads_are_remote(remote, monkeypatch, path):
    calls = upstream(monkeypatch, httpx.Response(200, json={'items': []}))
    assert remote.get(path).status_code == 200
    assert calls[0][1] == 'https://model.example' + path.split('?')[0]
    assert remote.get('/health').json()['model_loaded'] is False


@pytest.mark.parametrize('response,error,expected', [
    (None, httpx.ReadTimeout('timeout'), 504),
    (None, httpx.ConnectError('offline'), 503),
    (httpx.Response(500, text='private traceback'), None, 502),
    (httpx.Response(200, text='not JSON'), None, 502),
    (httpx.Response(200, json={'items': 'bad'}), None, 502),
    (httpx.Response(404, json={'detail': 'missing'}), None, 404),
])
def test_remote_failures_never_fall_back(remote, monkeypatch, response, error, expected):
    upstream(monkeypatch, response, error)
    result = remote.get('/api/recommend/movie/42')
    assert result.status_code == expected
    assert 'private traceback' not in result.text


def test_remote_favorite_checks_catalog_before_write(remote, monkeypatch):
    main.app.dependency_overrides[main.auth.current_user] = lambda: {'id': 'alice'}
    main.app.dependency_overrides[main.favorites_enabled] = lambda: None
    saved = []
    monkeypatch.setattr(main.favorites, 'add', lambda uid, mid: saved.append((uid, mid)))
    calls = upstream(monkeypatch, httpx.Response(200, json={'movieId': 42}))
    try:
        assert remote.put('/api/favorites/42', headers={'X-DA4-Request': '1'}).status_code == 200
        assert saved == [('alice', 42)]
        assert calls[0][1].endswith('/api/movies/42')
    finally:
        main.app.dependency_overrides.clear()


def test_standalone_catalog_contract(monkeypatch, tmp_path):
    class Catalog:
        svd_item_factors = None
        movie_to_idx = {42: 0}
        movies = [42]
        def movie_details(self, mid): return {'movieId': mid}
        def stats(self): return {'movies': 1}
        def search(self, q, limit): return [{'movieId': 42}]
    artifact = tmp_path / 'artifact.joblib'
    artifact.write_bytes(b'test-artifact')
    monkeypatch.setattr(model_api, 'get_model', lambda: Catalog())
    monkeypatch.setenv('MODEL_ARTIFACT_PATH', str(artifact))
    monkeypatch.setenv('MODEL_API_TOKEN', 'model-test-token')
    headers = {'X-Model-API-Key': 'model-test-token'}
    with TestClient(model_api.app) as client:
        health = client.get('/health')
        assert health.status_code == 200
        assert health.json()['model_loaded'] is True
        assert health.json()['catalog_size'] == 1
        assert client.get('/api/stats').status_code == 401
        assert client.get('/api/stats', headers=headers).json() == {'movies': 1}
        assert client.get('/api/movies/42', headers=headers).json() == {'movieId': 42}
        assert client.get('/api/movies/43', headers=headers).status_code == 404
        assert client.get('/api/search?q=Toy', headers=headers).json()['items'] == [{'movieId': 42}]


def test_favorites_uses_one_batch_request(remote, monkeypatch):
    main.app.dependency_overrides[main.auth.current_user] = lambda: {"id": "alice"}
    main.app.dependency_overrides[main.favorites_enabled] = lambda: None
    monkeypatch.setattr(main.favorites, "list_ids", lambda uid: [42, 43])
    calls = upstream(monkeypatch, httpx.Response(200, json={"items": [{"movieId": 42}, {"movieId": 43}]}))
    try:
        response = remote.get("/api/favorites")
        assert response.status_code == 200
        assert len(response.json()["items"]) == 2
        assert len(calls) == 1
        assert calls[0][0] == "POST"
        assert calls[0][1].endswith("/api/movies/batch")
        assert calls[0][2]["json"] == {"movie_ids": [42, 43]}
    finally:
        main.app.dependency_overrides.clear()


def test_empty_favorites_do_not_call_model(remote, monkeypatch):
    monkeypatch.setattr(main.favorites, "list_ids", lambda owner: [])
    main.app.dependency_overrides[main.auth.current_user] = lambda: {"id": "alice"}
    main.app.dependency_overrides[main.favorites_enabled] = lambda: None
    calls = upstream(monkeypatch, error=httpx.ConnectError("offline"))
    try:
        response = remote.get("/api/favorites")
        assert response.status_code == 200
        assert response.json() == {"items": []}
        assert calls == []
    finally:
        main.app.dependency_overrides.clear()


def test_group_balance_prefers_shared_candidate(remote, monkeypatch):
    def movie(mid, score):
        return {"movieId": mid, "recommendation_score": score}

    async def candidates(ids):
        if ids == [1]:
            return [movie(3, .9), movie(4, .4), movie(2, .3)]
        return [movie(4, .4)]

    monkeypatch.setattr(main, "taste_candidates", candidates)
    for strategy, first in (("average", 3), ("balanced", 4)):
        result = remote.post("/api/recommend/group", json={"members": [[1], [2]], "strategy": strategy})
        assert result.status_code == 200
        items = result.json()["items"]
        assert [item["movieId"] for item in items] == [first, 7 - first]
        assert items[0]["member_scores"] == ([.9, 0] if first == 3 else [.4, .4])


def test_taste_genres_prioritize_matching_films(remote, monkeypatch):
    films = [{"movieId": 2, "genres": "Drama"}, {"movieId": 3, "genres": "Comedy|Drama"}]
    calls = upstream(monkeypatch, httpx.Response(200, json={"items": films}))
    result = remote.post("/api/recommend/taste", json={"movie_ids": [1], "genres": ["Comedy"]})
    assert [item["movieId"] for item in result.json()["items"]] == [3, 2]
    assert calls[0][1].endswith("/api/recommend/personalized")
    assert calls[0][2]["json"]["movie_ids"] == [1]


def test_pick_filters_excluded_previous_genre_and_decade(remote, monkeypatch):
    films = [{"movieId": mid, "title": title, "genres": genre} for mid, title, genre in [
        (2, "Excluded (1994)", "Comedy"), (3, "Last pick (1995)", "Comedy"),
        (4, "Matching (1996)", "Comedy"), (5, "Wrong decade (2002)", "Comedy"),
        (6, "Wrong genre (1998)", "Action"),
    ]]
    upstream(monkeypatch, httpx.Response(200, json={"items": films}))
    result = remote.post("/api/recommend/pick", json={
        "movie_ids": [1], "genres": ["Comedy"], "decade": 1990,
        "excluded": [2], "previous": 3,
    })
    assert result.status_code == 200
    assert result.json()["items"] == [films[2]]
