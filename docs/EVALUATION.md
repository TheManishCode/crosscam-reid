# What is measured, and against which definition

A re-identification number is only meaningful with its protocol attached. This is the protocol this repository
implements, stated precisely enough that a reader can disagree with it.

## The setting

Single-gallery, single-query, closed-world: one query image at a time, scored against one gallery of known identities.

## The junk rule

For a query with identity `p` from camera `c`, a gallery item is **junk** when it has identity `p` and camera `c`. It is
neither a match nor a miss: it is removed before ranking, because a second view from the same camera cannot answer a
question about matching across cameras. The gallery item that is the query itself falls under the same rule.

A gallery item with identity `p` from a different camera is a **true match**. Everything else is a miss.

## Average precision

For one query, let the ranked gallery be `r1 … rn` and let `m` be the number of true matches that exist for that query
after the junk rule. Then

    AP = (1/m) · Σ  precision@k · 1[rk is a true match]

Dividing by `m` - the matches that exist - rather than by the matches retrieved is what makes a truncated gallery honest:
a system cannot raise its score by failing to retrieve the hard cases. Mean average precision is the mean of AP over all
queries that have at least one true match. Queries with no true match are reported, not scored, because an AP for them
is undefined rather than zero.

## Cumulative matching

`CMC@k` is the share of queries whose first true match appears within the first `k` positions. It is a coarse summary -
it discards everything after the first hit - which is why mAP is the headline and CMC is reported beside it, never
instead of it.

## Association

Tracklets are grouped across cameras. Two numbers are reported together, always:

* **purity** - the share of tracklets sitting in a group whose majority identity they share;
* **group count** - how many groups the pass produced.

Purity alone is trivially maximised by putting every tracklet in its own group, so it is meaningless without the group
count beside it. The claim this repository makes is "purity at a grouping that is not collapsed", and the benchmark
prints both.

## What is not claimed

The synthetic numbers in the README measure the code, not the world. The protocol above is the one Market-1501 results
are quoted under, and `reid.datasets` reads that benchmark's layout, so the same code path can produce the number that
would be a claim about accuracy. Until a run on real footage exists, no number here should be quoted as one.

## A negative result: per-camera score calibration

The obvious fix for a scene where cameras differ is to correct each camera's score offset before applying a threshold -
estimate how a camera's items score against everything else, subtract half of each pair's offsets, and the threshold then
refers to the people rather than to the lighting. It was built and measured on this data, and it does not help:

| scene | best global accuracy | best threshold | per-pair accuracy spread |
| --- | --- | --- | --- |
| cameras with colour gain and bias | 0.983 | 0.749 | 0.041 |
| the same, calibrated | 0.983 | 0.450 | 0.041 |
| two cameras heavily blurred | 0.981 | 0.704 | 0.038 |
| the same, calibrated | 0.982 | 0.426 | 0.038 |

The correction moves every score by very nearly the same amount, so it changes the number a threshold should be and not
the ranking, the accuracy, or how evenly a single threshold behaves across camera pairs. The reason is that the
descriptor's L2 normalisation already removes most of a camera's uniform colour shift; what remains is not an offset.

The module was removed rather than kept unused. It is written down here because the next person will have the same idea,
and the useful outcome of that idea is the measurement, not the code: on this data the per-camera offsets are within
0.05 of each other, so there is nothing for a calibration to fix. On real footage - where resolution, viewpoint and
occlusion differ per camera - it may well earn its place, and that is a question for a run on a real dataset rather than
for the synthetic one.
