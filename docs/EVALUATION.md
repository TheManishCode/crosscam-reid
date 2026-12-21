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

## What breaks under occlusion and frame-edge crops

The scene models two ordinary deployment failures: a passer-by covering part of a body, and a bounding box clipping a
person at the frame edge. Measured on 30 identities, seed 7, single-gallery protocol, across descriptor grids:

| scene | grid 1x1 | grid 2x2 | grid 4x4 |
| --- | --- | --- | --- |
| clean | 0.7332 | 0.9639 | 0.9944 |
| 30% of sightings clipped at an edge | 0.8476 | 0.9579 | 0.9834 |
| 60% of sightings clipped | 0.7127 | 0.8528 | 0.8671 |
| half of sightings occluded | 0.5902 | 0.7882 | 0.9192 |
| half occluded and half clipped | 0.5477 | 0.7709 | 0.7998 |

**Spatial pooling is the whole game.** A single global histogram loses 0.26 mAP to a 4x4 grid on clean data, and 0.33
under occlusion. Where the colours are is most of what identifies a person, and a descriptor that discards position is
discarding the signal.

**Finer pooling is more robust than coarser, not just better.** Under half-occlusion a 4x4 grid keeps 0.9192 where a 2x2
keeps 0.7882: an occluder covers a contiguous block, so the cells it does not touch still carry clean evidence, and there
are more of them.

**Clipping costs once the person is not two flat blocks.** The generator used to give each identity a torso colour and a
leg colour and nothing else, which made clipping half of a person free - the other half was still there and just as
identifying - and the benchmark reported cropping as an improvement. Identity now carries a pattern across the body, a
vertical band, coarse texture and proportions, and the same measurement turns into a loss: 0.9639 to 0.9579 for a mild
clip and 0.8528 for a heavy one.

**One residue is worth naming.** The global histogram still gains from a mild clip (0.7332 to 0.8476). It cannot tell
where anything is, so it benefits when the least informative rows - the edges of the silhouette - are removed. No gridded
descriptor shows that behaviour, which is one more reason the grid is not optional.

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

## What breaks under occlusion and frame-edge crops

The scene now models two ordinary deployment failures: a passer-by covering part of a body, and a bounding box clipping a
person at the frame edge. Measured on 30 identities, seed 7, single-gallery protocol:

| scene | grid 1x1 mAP | grid 2x2 mAP | grid 4x4 mAP |
| --- | --- | --- | --- |
| clean | 0.7192 | 0.8828 | 0.8828 |
| 30% of sightings clipped at an edge | 0.7774 | 0.9341 | 0.9278 |
| half of sightings occluded | 0.6499 | 0.8569 | 0.8491 |
| half occluded and half clipped | - | 0.7506 | - |

Three claims survive from that table, and one does not.

**The grid earns its place.** A single global histogram scores 0.7192 where a 2x2 grid scores 0.8828 on the same patches.
Layout is not decoration: a global histogram throws away where the colours were, and this is the measurement that says so.

**Occlusion is what the grid is for.** A contiguous block covering part of the body costs the global histogram 0.069 and
the grid 0.026. The grid localises the damage to the cells the occluder covers; a global histogram spreads it over
everything.

**Heavy clipping costs, and so does both at once.** Clipping 60% of the height takes the grid from 0.8828 to 0.8125, and
half-and-half to 0.7506.

**Mild clipping appears to help, and that is an artifact.** Clipping 30% of the height raises the score to 0.9341, which
no real system should expect. The reason is the generator: each identity's torso and legs are independently random, so
clipping half the body loses no identity information at all, while removing the boundary between the two blocks - which
is the noisiest thing the descriptor sees. Real people do not carry their identity twice over. The number is reported
here rather than quietly dropped because it is a property of the scene, not of the method, and the next person to run
this benchmark deserves to know which of the two they are looking at.

The fix is a richer appearance model - identity carried in texture and pose rather than two flat blocks - and that is the
next change to the generator, not a change to the descriptor.

## Choosing the grid, across seeds

One seed proves nothing about a default, so the grid choice was measured on three (0, 7, 13), 30 identities each, and
reported as mean ± standard deviation of mAP:

| scene | grid 2x2 | grid 4x4 |
| --- | --- | --- |
| clean | 0.8833 ± 0.0957 | 0.9432 ± 0.0604 |
| 30% of sightings clipped | 0.8259 ± 0.1237 | 0.8955 ± 0.0833 |
| 60% of sightings clipped | 0.7414 ± 0.1293 | 0.7748 ± 0.1068 |
| half occluded | 0.7643 ± 0.0670 | 0.8841 ± 0.0675 |
| half occluded and half clipped | 0.7147 ± 0.0497 | 0.7398 ± 0.0622 |

The finer grid is ahead in every scene, by the widest margin where it matters most (0.12 mAP under half-occlusion), and
its spread is smaller in three of the five. The cost is a wider embedding - 384 values against 96 - which takes one
gallery search from 0.021 ms to 0.026 ms on 120 items: five microseconds for a sixth of a mAP point.

So 4x4 is the default, and this table is why. The number to watch is the 60%-clipped row, where the two grids are closest:
when clipping is that severe there is little left for extra cells to look at, and that is the regime where a heavier
backbone would have to earn its place rather than a finer grid.

## What the travel-time veto is worth

The veto is the claim this repository makes about cross-camera work: appearance scores a candidate, physics removes the
impossible ones. Two ways to check that claim, and the first one fails to say anything.

**On the default descriptor, nothing is ever wrong.** Sweeping the association threshold from 0.75 to 0.97 on the clean
scene, at half-occluded and at eight-in-ten occluded, purity is 1.000 at every setting with or without the veto. The
scene is simply too easy for appearance at that strength; a constraint cannot show its value where no mistakes are made.

**With a weak descriptor it shows immediately.** Using a single global histogram - the weakest descriptor here - so that
appearance alone is ambiguous, and counting candidate pairs above a threshold with and without the veto:

| threshold | pairs without veto (true / false) | pairs with veto (true / false) |
| --- | --- | --- |
| 0.60 | 60 / 590 | 60 / 345 |
| 0.70 | 60 / 283 | 60 / 156 |
| 0.80 | 55 / 79 | 55 / 43 |

The veto never removes a true pair and removes between a quarter and a half of the false ones. That is the property worth
having: a constraint that also discarded true pairs would be a trade-off to tune, and this one is a free filter - which is
why it runs before the ranking rather than as a penalty inside it.

`associate(..., use_time_veto=False)` exists so this is a measurement anyone can repeat, and the test suite asserts the
two halves of the claim: same true pairs, fewer false ones.
