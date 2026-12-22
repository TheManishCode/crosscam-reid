# How the pieces fit

This is a map of the repository for someone who has to change it. It says what each module owns, what crosses a
boundary, and where the honest limits are.

## The two paths

There are two ways through this code, and they share everything below the embedder.

**Retrieval.** A patch goes through an `Embedder` to a unit vector. `Gallery` holds a matrix of those vectors and answers
a query with the closest items by cosine similarity. `metrics` scores those answers under the single-gallery protocol.
`datasets` and `evaluate` are how a real benchmark reaches the same path.

**Association.** Detections are grouped per camera into `Tracklet`s, each with one averaged embedding. `associate` then
decides which tracklets in different cameras are the same person: appearance scores the candidates, travel time removes
the impossible ones, and a greedy pass groups what remains.

```
patches ──▶ Embedder ──▶ unit vectors ──┬──▶ Gallery ──▶ hits ──▶ metrics (mAP, CMC)
                                        │
                                        └──▶ Tracklet ──▶ associate ──▶ groups ──▶ purity + group count
```

## Module boundaries

| Module | Owns | Does not own |
| --- | --- | --- |
| `embed` | the `Embedder` protocol and a dependency-free descriptor | anything about ranking or scoring |
| `backbone` | checkpoint verification and preprocessing for a torch module | which model to use |
| `gallery` | the vector index and its memory behaviour | where vectors come from |
| `metrics` | the evaluation protocol | how features are produced |
| `tracklets` | grouping detections, then grouping tracklets across cameras | what a person looks like |
| `datasets` | reading a benchmark's conventions | what to do with the data |
| `evaluate` | running a whole split end to end | the protocol itself |
| `store` | persistence of a gallery, with a version and a width | when to save |
| `api` | HTTP surface, readiness, startup | the algorithm behind a search |
| `synthetic` | a scene with known ground truth | anything that ships |

The boundaries are drawn so that the two things most likely to be wrong - the protocol and the index - can be tested
against their own definitions, without a dataset and without a model.

## What crosses a boundary

Only three things: unit-length float vectors, plain dataclasses (`Component`-free: `Tracklet`, `SearchHit`, `Item`), and
exceptions. No module reaches into another's internals, which is why the gallery can be swapped for an approximate index
without touching the association code, and the descriptor can be swapped for a backbone without touching either.

## Where the failures are expected

**A model that cannot be trusted.** `TorchScriptBackbone` verifies a checkpoint's sha256, declared dimension and input
size before it runs, and refuses a model whose output width contradicts its declaration. An untrained or wrong
checkpoint still produces unit vectors and still scores, so the check has to happen before the number exists.

**Preprocessing drift.** Normalisation and resize live in one tested function rather than inside the model, because a
network fed `[0, 1]` patches instead of ImageNet-normalised ones produces confident nonsense.

**A stale gallery.** `store` writes a format version and a dimension and refuses a mismatch at load. `api` loads at
startup, so the failure is a failed deploy rather than a wrong first answer.

**A constraint that quietly costs.** The travel-time veto runs before ranking, never after: a perfect appearance match
that physics forbids is not a candidate. `docs/EVALUATION.md` measures what it removes.

## The honest limit

Everything above is engineering, and it is tested. What is not here is a real backbone with a real checkpoint and a run
on real footage. The synthetic scene exists so the protocol, the index and the association can be tested exactly; its
numbers measure this code, not the world. The moment a real dataset is available, the path is `datasets` → `evaluate`
with a `TorchScriptBackbone`, and the protocol does not change.
