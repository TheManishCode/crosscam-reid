# crosscam-reid

Cross-camera person re-identification: the parts that decide whether a deployment works.

A re-identification system is not one model. It is an embedding, a gallery that answers in bounded time, an association
step that turns per-camera detections into people, and an evaluation that does not lie about any of it. This repository
builds those parts with tests, and keeps the model swappable: a dependency-free appearance descriptor runs on any CPU,
and a torch backbone drops in behind the same interface when a dataset and a GPU are available.

## What is here

| Module | What it does |
| --- | --- |
| `reid.metrics` | mAP and CMC under the single-gallery protocol, with the junk rule the benchmark defines |
| `reid.synthetic` | a deterministic multi-camera scene generator, so the pipeline is testable without a dataset |
| `reid.embed` | appearance descriptors behind one interface, normalised for cosine retrieval |
| `reid.gallery` | a blocked, vectorised gallery index |
| `reid.tracklets` | per-camera tracklet building and cross-camera association |
| `reid.api` | an ingest/search service |

## The claim this repository makes

No number here is a claim about real-world accuracy. The synthetic generator exists so the engineering - the protocol,
the index, the association - can be tested exactly; a score on synthetic data measures the code, not the world. The
honest number to publish is the one from Market-1501 or DukeMTMC, and the harness for that is the same code path.

## Status

Under construction. Each commit is one tested slice.
