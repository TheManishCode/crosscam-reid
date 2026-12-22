"""The service is tested through its HTTP surface, which is the only thing a caller sees."""

import pytest
from fastapi.testclient import TestClient

from reid.api import create_app


def _client() -> TestClient:
    return TestClient(create_app(dimension=4))


def test_liveness_does_not_depend_on_the_gallery():
    client = _client()
    assert client.get("/health").json() == {"status": "ok"}


def test_readiness_fails_before_anything_is_ingested():
    client = _client()
    response = client.get("/ready")
    assert response.status_code == 503


def test_readiness_passes_after_an_ingest():
    client = _client()
    client.post("/gallery", json={"items": [{"identity": 1, "camera": 0, "embedding": [1, 0, 0, 0]}]})
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    assert body["items"] == 1


def test_search_returns_the_closest_identity():
    client = _client()
    client.post(
        "/gallery",
        json={
            "items": [
                {"identity": 1, "camera": 0, "embedding": [1, 0, 0, 0]},
                {"identity": 2, "camera": 0, "embedding": [0, 1, 0, 0]},
            ]
        },
    )
    hits = client.post("/search", json={"embedding": [0.9, 0.1, 0, 0], "k": 1}).json()["hits"]
    assert hits[0]["identity"] == 1


def test_search_before_any_ingest_is_a_503_not_an_empty_list():
    client = _client()
    assert client.post("/search", json={"embedding": [1, 0, 0, 0]}).status_code == 503


def test_an_embedding_of_the_wrong_width_is_rejected_with_the_expected_width():
    client = _client()
    response = client.post("/gallery", json={"items": [{"identity": 1, "camera": 0, "embedding": [1, 0]}]})
    assert response.status_code == 422
    assert "4" in response.json()["detail"]


def test_the_junk_rule_is_available_to_a_caller():
    client = _client()
    client.post(
        "/gallery",
        json={
            "items": [
                {"identity": 1, "camera": 0, "embedding": [1, 0, 0, 0]},
                {"identity": 1, "camera": 1, "embedding": [0.9, 0.1, 0, 0]},
            ]
        },
    )
    hits = client.post(
        "/search", json={"embedding": [1, 0, 0, 0], "k": 5, "exclude_identity": 1, "exclude_camera": 0}
    ).json()["hits"]
    assert [(hit["identity"], hit["camera"]) for hit in hits] == [(1, 1)]


def test_a_saved_gallery_is_served_from_the_first_request(tmp_path):
    import numpy as np

    from reid.gallery import Gallery
    from reid.store import save_gallery

    gallery = Gallery(4)
    gallery.add(
        np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]]),
        np.array([1, 2]),
        np.array([0, 1]),
    )
    path = tmp_path / "gallery.npz"
    save_gallery(gallery, path)

    client = TestClient(create_app(dimension=4, gallery_path=path))
    assert client.get("/ready").json()["items"] == 2
    hits = client.post("/search", json={"embedding": [1, 0, 0, 0], "k": 1}).json()["hits"]
    assert hits[0]["identity"] == 1


def test_a_gallery_of_the_wrong_width_fails_the_start_rather_than_the_first_request(tmp_path):
    import numpy as np

    from reid.gallery import Gallery
    from reid.store import save_gallery

    gallery = Gallery(4)
    gallery.add(np.array([[1.0, 0, 0, 0]]), np.array([1]), np.array([0]))
    path = tmp_path / "gallery.npz"
    save_gallery(gallery, path)
    with pytest.raises(ValueError, match="512"):
        create_app(dimension=512, gallery_path=path)


def test_a_missing_gallery_file_fails_the_start(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(dimension=4, gallery_path=tmp_path / "absent.npz")
