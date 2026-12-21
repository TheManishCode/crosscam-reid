# crosscam-reid

Cross-camera person re-identification: the parts that decide whether a deployment works.

A re-identification system is not one model. It is an embedding, a gallery that answers in bounded time, an association
step that turns per-camera sightings into people, and an evaluation that does not lie about any of them. This repository
builds those parts with tests, and keeps the model swappable: a dependency-free appearance descriptor runs on any CPU,
and a torch backbone drops in behind the same interface.

## What it does

```python
from reid.embed import AppearanceDescriptor
from reid.gallery import Gallery
from reid.metrics import evaluate
from reid.synthetic import generate_scene
from reid.tracklets import associate, build_tracklets

scene = generate_scene(identities=40, cameras=4, sightings=3, seed=0)
descriptor = AppearanceDescriptor()
```

| Module | What it does |
| --- | --- |
| `reid.metrics` | mAP and CMC under the single-gallery protocol, with the junk rule the benchmark defines |
| `reid.synthetic` | a deterministic multi-camera scene, so the pipeline is testable without a dataset |
| `reid.embed` | appearance descriptors behind one interface, normalised for cosine retrieval |
| `reid.gallery` | a blocked, vectorised gallery index |
| `reid.tracklets` | per-camera tracklet building and cross-camera association with a travel-time veto |
| `reid.api` | an ingest/search service with separate liveness and readiness |
| `reid.benchmark` | one command that measures the whole path |

## The measurement

```
$ python -m reid.benchmark --identities 40 --seed 0
synthetic scene, seed 0, occlusion 0.0, crop 0.0
  identities           40.0000
  sightings            120.0000
  map                  0.9762
  rank1                1.0000
  rank5                1.0000
  association_purity   1.0000
  groups               89.0000
  tracklets            120.0000
  search_ms            0.0236
```

**Read that honestly.** These numbers measure this code on generated data: people whose appearance is a pattern,
texture and proportion, seen through cameras with different colour responses. They are a test that the pipeline works end to end and that the
protocol is implemented as specified. They are not accuracy on real footage, and no number here should be quoted as if
they were. The honest headline number for a re-identification system comes from Market-1501 or DukeMTMC, and the code
path that produces it is the same one above: swap the embedder, feed real crops, keep the metrics.

The association number is reported with its group count for a reason. Purity alone rewards the degenerate answer of one
group per tracklet, so perfect purity over 89 groups from 120 tracklets is the claim - not 1.00 on its own.

## Design decisions worth knowing

**The time veto runs before the ranking.** Two cameras cannot show the same person closer together than the travel time
between them, so impossible pairs are removed rather than down-weighted. A perfect appearance match that physics forbids
is never a candidate.

**Junk is dropped inside the ranking, not after it.** A gallery item sharing the query's identity and camera is not a
match and not a miss. Filtering a top-k afterwards returns fewer results than asked for whenever junk ranked highly.

**Average precision divides by the matches that exist.** Not by the hits found, which would reward a system for missing
hard matches.

**The descriptor's grid is 4x4 because it was measured.** Across three seeds and five scenes it beat 2x2 every time, by
0.12 mAP under half-occlusion, for five microseconds per search. The table is in docs/EVALUATION.md.

**Blocking is tested for equality.** The gallery search runs in blocks to bound memory, and a block of 7 must rank
exactly like a block of 4096. A blocked index that ranks differently is a defect that appears only under load.

**The torch path refuses rather than lies.** `TorchEmbedder` raises with an explanation until a checkpoint is wired in.
An untrained backbone still produces unit vectors, still scores, and still looks like a result.

## Development

```
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && python -m pytest -q
```

CI runs that on Python 3.10 through 3.13.

## Status

The engineering is here and tested: metrics, index, association, service. What is missing is a real backbone and a real
dataset, which is the next slice and the only way the numbers above become claims about the world.
