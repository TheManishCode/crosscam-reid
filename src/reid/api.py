"""The serving path: ingest sightings, search them, and say whether you are able to.

Two endpoints do the work and two answer for the process. Liveness and readiness are separate on purpose: a process that
is running but has no gallery loaded is not ready to answer a search, and a load balancer that conflates the two sends
traffic to a service that will fail it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from reid.gallery import Gallery
from reid.store import load_gallery

__all__ = ["Item", "SearchRequest", "create_app"]


class Item(BaseModel):
    """One gallery item: an embedding and what it belongs to."""

    identity: int
    camera: int
    embedding: list[float]


class IngestRequest(BaseModel):
    items: list[Item] = Field(min_length=1)


class SearchRequest(BaseModel):
    embedding: list[float]
    k: Annotated[int, Field(ge=1, le=100)] = 10
    exclude_identity: int | None = None
    exclude_camera: int | None = None


def create_app(dimension: int = 512, *, gallery_path: Path | None = None) -> FastAPI:
    """Build the service.

    ``gallery_path`` is how a restarted process comes back serving: a service that embeds a day of footage should not
    have to embed it again to answer the first request. The file is loaded and verified at construction rather than on
    the first search, so a mismatch is a failed start - visible in a deploy - instead of a first request that returns
    wrong neighbours.
    """
    app = FastAPI(title="crosscam-reid", version="0.1.0")
    app.state.dimension = dimension
    if gallery_path is None:
        app.state.gallery = Gallery(dimension)
    else:
        app.state.gallery = load_gallery(gallery_path, expected_dimension=dimension)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, object]:
        gallery: Gallery = app.state.gallery
        if len(gallery) == 0:
            raise HTTPException(status_code=503, detail="no gallery loaded")
        return {"status": "ready", "items": len(gallery), "dimension": gallery.dimension}

    @app.post("/gallery")
    def ingest(request: IngestRequest) -> dict[str, int]:
        gallery: Gallery = app.state.gallery
        import numpy as np

        widths = {len(item.embedding) for item in request.items}
        if widths != {gallery.dimension}:
            raise HTTPException(
                status_code=422,
                detail=f"every embedding must have {gallery.dimension} values, got {sorted(widths)}",
            )
        gallery.add(
            np.array([item.embedding for item in request.items], dtype=float),
            np.array([item.identity for item in request.items]),
            np.array([item.camera for item in request.items]),
        )
        return {"items": len(gallery)}

    @app.post("/search")
    def search(request: SearchRequest) -> dict[str, object]:
        import numpy as np

        gallery: Gallery = app.state.gallery
        if len(gallery) == 0:
            raise HTTPException(status_code=503, detail="no gallery loaded")
        if len(request.embedding) != gallery.dimension:
            raise HTTPException(
                status_code=422,
                detail=f"the query must have {gallery.dimension} values, got {len(request.embedding)}",
            )
        hits = gallery.search(
            np.array(request.embedding, dtype=float),
            k=request.k,
            exclude_identity=request.exclude_identity,
            exclude_camera=request.exclude_camera,
        )
        return {
            "hits": [
                {"identity": hit.identity, "camera": hit.camera, "score": hit.score, "index": hit.index} for hit in hits
            ]
        }

    return app


app = create_app()
