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
