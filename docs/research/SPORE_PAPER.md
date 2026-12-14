# SPORE: Sparse Perception with Open-vocabulary Retrieval and Evidence

> **Extended Experiment Log & Appendix (Nov 2026).** The single canonical paper submission draft is [SPORE_PAPER_SUBMISSION.md](SPORE_PAPER_SUBMISSION.md), and Ego4D v2.1 benchmark evaluations are in [EGO4D_EVAL.md](EGO4D_EVAL.md).

Status: extended appendix / experiment log. Branch `research/spore-perception`.
Everything below is measured on the current prototype unless marked as a
hypothesis. Numbers are pseudo-GT numbers, not human-annotated benchmark
numbers; see Threats to Validity.

## Abstract

Always-on egocentric memory systems face a tension: dense perception is
expensive and vocabulary-bound, while storing raw video is cheap only until a
user asks a question. We present **SPORE**, a label-free, interaction-centric
perception layer that stores sparse visual evidence during ingest and binds
semantics only at query time. SPORE keeps frames when motion, hands, or visual
change make them informative; proposes object-agnostic crops; embeds them with
CLIP; and stores compressed full keyframes as query-time context. A query
routes question terms to capsules, runs an open-vocabulary detector only on a
few retained keyframes, and fuses detections across time into instance tracks.
The store separates a compact index (metadata, embeddings, provenance) from
compressed evidence blobs, so an LLM can read the index without loading pixels. On
three short egocentric clips, SPORE localises 0.75-1.00 of dense-detectable
objects at loc@.3 with 5-8 detector calls per query versus 128-150 for dense
sampling; a compact 300-capsule store cuts the 257 s HoloAssist z210 store
from 44.2 MB to 7.55 MB while preserving localisation, and an answer touches
only 35-66 KB of evidence (0.5-2.1% of the store). Fine-object counting remains source-resolution-bound
as well as detector-bound. An opt-in grounded-state extension answers explicit
presence, persistence and movement questions; it reaches 16/19 and 11/13 with
zero false presences on two clips, but its living-room persistence and motion
answers follow 2-D support labels rather than object motion and are not yet
reliable.

## 1. Introduction

Egocentric assistants need to answer questions about objects, actions, and
locations long after the video was recorded. Two common designs fail in
opposite directions:

1. Run a detector or VLM on every frame. Accurate on seen classes, expensive,
   and still blind to objects outside the detector vocabulary.
2. Store video and retrieve frames at query time. Cheap at ingest, but the
   retrieval problem is pushed to query time and raw video is not LLM-readable.

SPORE's thesis is **perceive less, name later**. Ingest should record evidence
of *where something changed or was touched* without deciding what it is. A
query supplies the vocabulary and pays for semantic perception only when it is
needed.

The contribution is a working system and a measurement protocol:

- A label-free capsule memory built from motion, hands, saliency, and grid
  proposals, with bounded views and interaction-aware eviction.
- Retained full keyframes as late-binding context; this is the largest single
  accuracy gain in our ablations.
- Cross-frame detection fusion and tightness-aware capsule attribution for
  instance disambiguation and provenance.
- A two-tier store: compact JSON index plus lazily loaded JPEG evidence.
- Self-supervised evaluation questions generated from dense pseudo-GT tracks,
  to reduce overfitting to a handful of hand-written QA items.

## 2. Related Work

- **SmartRes / Q-Gate / EgoP2C / WISH / EgoLoc** motivate query-conditioned,
  sparse, or interaction-centric egocentric perception.
- **Open-vocabulary detectors** (YOLO-World) provide query-time naming but have
  a fixed prompt set per call and miss very small objects.
- **CLIP** provides cheap image-text routing but is weak on fine-grained
  egocentric crops; we use it for routing and as a fallback, not as ground
  truth.
- **Video-language models** can answer questions directly but are too expensive
  for always-on ingest and obscure provenance.

SPORE is complementary: it is a memory layer that can feed a VLM or graph
builder later, not a replacement for Chronicle's graph or query engine.

## 3. Method

### 3.1 Sparse causal ingest

Decode at a low rate (4 fps in all reported runs). Estimate affine camera
motion and compare motion-compensated frames. Retain a frame when:

- it is the first frame;
- change exceeds `change_threshold`;
- a hand is present and large enough;
- camera pan ends;
- `keyframe_max_gap` elapses.

This yields roughly 0.3-0.5 keyframes per second on the test clips, instead of
processing every frame.

### 3.2 Label-free capsules

On each keyframe, propose boxes from:

- hand boxes at three padding scales plus a polar hand lattice;
- motion connected components;
- saliency peaks at multiple scales and aspect ratios;
- high-detail regions;
- a 48 px grid.

Candidates are scored by detail, hand overlap, motion, saturation, a
lower-centre prior, and size. A diversity pass enforces one candidate per grid
cell and suppresses near-duplicate HSV descriptors. The best crops are embedded
with OpenCLIP ViT-B/32 and matched to existing capsules by appearance plus a
spatial gate. No class label is required at ingest.

Each capsule keeps at most five best views, contact windows, and a running
prototype. A hard budget (`max_capsules=300` by default) evicts capsules by
interaction priority: contact, hand overlap, motion, view quality, recency.

### 3.3 Context frames and two-tier storage

A small crop is often insufficient: a knife held under a hand may be invisible
in the crop. SPORE stores compressed full keyframes (`context_quality=82`,
minimum 0.75 s apart) for query-time re-detection. This is method, not a debug
artifact.

To keep the store LLM-friendly, `CapsuleStore.save(path, split=True)` writes:

- `index.json`: capsules, views, embeddings, actions, contacts, scene/text
  records, and `file:` references;
- `<stem>_evidence/`: JPEG context frames and, when requested, WebP capsule
  crops and scene thumbnails.

`CapsuleStore.load` resolves references transparently. A monolithic store is
still available for compatibility.

Views are routing indices, not the primary evidence.  Setting
`include_view_images=False` keeps view boxes and embeddings but drops view
pixels; context frames remain the localisation evidence.  Scene thumbnails are
also redundant: all but one retained scene across the four stores is within
0.5 s of a context frame (188/189 on z210, all on the short clips), so
`include_scene_images=False` keeps the scene embeddings and timestamps while
resolving scene evidence from that context.  With WebP crops, adaptive fusion,
and both pixel budgets omitted, the current split stores fall from
5.00/3.75/5.98/13.35 MB to **3.11/1.95/3.11/7.55 MB** for Cook, Switch, Play,
and z210, a 38-48% reduction.  All headline answers and detector-call counts
are unchanged: Cook .70 / IoU .826 / 7.9 calls, Switch .875 / .611 / 7.4,
Play 1.00 / .475 / 5.0, z210 .05 / .77 / 12.7.  The JSON index remains
human-readable at 1.0-2.3 MB.  The benchmark dumper therefore omits both
capsule and scene pixels by default (`--view-pixels` and `--scene-pixels`
retain them) and can write the split index with `--dump-split`.  Keep those
pixels only when crop- or scene-level inspection must work without context
frames.

### 3.4 Query routing and late binding

A question is parsed into object terms. Each term is embedded and compared with
capsule prototypes; routing adds contact, recency, and timestamp priors, then a
greedy diversity pass. For the top capsules:

1. Select a small number of views, ranked by quality, text similarity, and
   temporal proximity to the question timestamp.
2. Decode the nearest retained context frame.
3. Run YOLO-World with the query term plus support labels.
4. Fuse detections across up to five nearby contexts into tracks using IoU,
   centre distance, and area ratio.
5. Score tracks by a temporally weighted geometric mean of confidence, so a
   one-frame false positive loses to a persistent instance.
6. Attach the track to the capsule with the best combination of coverage,
   proximity, and crop tightness.
7. Verify with CLIP when the detector is weak; abstain below a confidence
   threshold.

### 3.5 Answer operators

- **Location:** best binding's box and timestamp, with support surface.
- **Counting:** peak simultaneous occupancy, persistent tracks, and spatial
  clustering of fragmented tracks.
- **Colour:** HSV vote over the central 70% of the bound region, ignoring
  low-saturation pixels.
- **Support:** detector pass with support labels only.
- **Action / first touch:** action capsules and forward context scans. The
  first-touch scan requires a detected object box to contain a MediaPipe
  fingertip (within a small padding), falling back to hand-box overlap when
  fingertips are unavailable. This distinguishes touching from an object that
  merely appears behind a large, merged hand box.
- **Abstention:** no binding, count zero with no evidence, or confidence below
  threshold.

## 4. Experimental Protocol

### 4.1 Clips

| Clip | Length | Domain | Notes |
|---|---:|---|---|
| `aria_cook_45s.mp4` | 45 s | kitchen | knife, toaster, cup, plate, rice cooker, cutting board |
| `holoassist_switch_34s.mp4` | 34 s | tabletop repair | two joy-cons, switch console, fine accessories |
| `aria_play_45s.mp4` | 45 s | play | book, chair, shoe, table; held-out third domain |
| `holoassist_z210_257s.mp4` | 257 s | long tabletop session | 40 questions, long-video stress test |

### 4.2 Pseudo-ground truth

We run YOLO-World densely at 4 fps on 640 px frames as pseudo-GT. This is not
human annotation. It under-detects fine objects and sometimes emits duplicate
boxes; all retention and localisation numbers should be read as
**detector-relative**.

### 4.3 Metrics

- **Store retention:** at least one capsule view covers the dense target box
  (intersection over target area >= .50 or IoU >= .30) within 0.35 s.
- **Localisation@0.3 / @0.5:** IoU of the tight binding box with the dense
  target near the answer timestamp.
- **Semantic accuracy:** expected answer token (or numeric/temporal constraint)
  appears in the composed answer.
- **Detector calls per query:** includes routing, context binding, fusion,
  counting, and support inference.
- **Store bytes:** compact split store on disk (JSON index plus evidence
  blobs); monolithic JSON sizes are noted where relevant.
- **Evidence bytes per answer:** unique evidence bytes attached to the
  answer's provenance chain (retained context, plus a scene thumbnail only if
  one was stored), not the whole store. This approximates what an LLM-side
  reader would fetch from the split evidence directory for one question.

### 4.4 Held-out automatic questions

`scripts/spore_autoeval.py` tracks dense detections and asks only about labels
seen in at least three frames. Questions are generated automatically, so the
question set is not hand-tuned per clip. When several instances of a label are
visible, the prompt becomes "Where is a X?" and any instance is accepted;
otherwise the exact track is scored. We report both target-instance and
any-instance localisation.

## 5. Results

### 5.1 Main results

Hand-written QA sets:

| Domain | Semantic | loc@.3 | loc@.5 | mean IoU | Compact store | Calls/query | Dense calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cook 45 s | .70 | 1.00 | 1.00 | .826 | 3.11 MB | 7.9 | 150 |
| Switch 34 s | .875 | .75 | .75 | .611 | 1.95 MB | 7.4 | 128 |
| Play 45 s | 1.00 | .667 | .667 | .475 | 3.11 MB | 5.0 | 150 |
| z210 257 s (300 caps) | .05 | 1.00 | 1.00 | .77 | 7.55 MB | 12.7 | 962 |

Compact stores are split index plus evidence blobs with capsule view pixels
and scene thumbnails omitted; context frames remain.  Full split stores that
retain both pixel sets are 5.00/3.75/5.98/13.35 MB, and monolithic stores are
6.46/4.69/7.74/17.07 MB.

Calls/query use the default context-first binding, which does not re-detect
retained crops; batch prefetch is a separate session-level optimisation
(Section 5.7).  The default is hybrid detector plus CLIP fallback; Section
5.13 separates the two sources.

Adaptive box fusion explains the Cook localisation gain.  A track whose five
context detections agree (mean pairwise IoU at least .4) keeps the smoother
weighted mean box.  A spatially inconsistent track, such as the moving cup,
instead uses the detection nearest the question time and that detection's
support.  On Cook this raises mean IoU from .692 to **.826** and loc@.5 from
.75 to **1.00** without changing semantic accuracy (.70); the cup box alone
goes from .33 to .86 IoU.  Switch (.611) and Play (.475) are unchanged.
Using the representative box unconditionally is not safe: it raises Cook but
drops Switch to .533 and Play to .217, so the stability gate is required.

The gain is conditional on whether the ingest actually contains a spatially
inconsistent query-time track, and it is not invariant to sampling phase.  At
4.4 fps the adaptive/mean comparison is .826/.692 IoU and loc@.5 1.00/.75 at
the same .70 semantic accuracy, reproducing the 4.0 fps gain.  At 3.6 fps both
modes score .371 IoU, loc@.3 .50, semantic .40: that ingest loses the cup
evidence (store retention .75, dense detection only 4/7), so the trigger has
nothing to repair.  Absolute scores are therefore ingest-phase sensitive;
adaptive fusion is a targeted fix for inconsistent tracks, not a universal
accuracy gain.

The z210 aggregate is dominated by task mix, not by a single perception
failure. In the timed 40-question baseline, semantic accuracy is 2/40: one
object-identity answer and one count. Per category:

| Category | Questions | Correct | What the question needs |
|---|---:|---:|---|
| object identity | 8 | 1 | object capsule / detector |
| object location | 6 | 0 | place label ("Work Table"), not an object box |
| counting | 6 | 1 | contact or instance evidence |
| temporal order | 6 | 0 | action sequence / verbs |
| activity | 6 | 0 | action recognition |
| error correction | 8 | 0 | instructor speech / narration |

Six location questions ask for a place label, eight error-correction questions
require speech, and the temporal/activity questions require verbs. Only the
identity and counting questions are inside the current object-memory scope,
where the system scores 2/14. z210 has no audio stream, so a narration/ASR
route cannot be tested on this file.

Automatic held-out questions (10 per short clip):

| Domain | Semantic | loc@.3 | mean IoU | any-instance loc@.3 | Calls/query |
|---|---:|---:|---:|---:|---:|
| Cook | 1.00 | .90 | .781 | .90 | 4.1 |
| Play | 1.00 | .90 | .710 | .90 | 5.9 |
| Switch | 1.00 | .667 | .475 | .889 | 8.0 |

The automatic numbers are higher than the hand-written numbers because the
questions are simpler ("Where is X?") and because the dense tracker only asks
about objects it can see. They are useful for measuring routing and instance
ambiguity, not for claiming general video understanding.

Automatic held-out Aria domains (12 per 45 s clip, budget 8):

| Domain | Semantic | loc@.3 | mean IoU | Calls/query | Dense calls |
|---|---:|---:|---:|---:|---:|
| Eating (`eat_0`) | 1.00 | .917 | .711 | 3.33 | 150 |
| Cleaning (`clean_0`) | 1.00 | .833 | .678 | 4.50 | 150 |
| Social (`play_3`) | 1.00 | .917 | .719 | 4.75 | 150 |
| Outdoor (`walk_0`) | 1.00 | .833 | .617 | 5.25 | 150 |
| All | 1.00 | .875 | .681 | 4.46 | 150/clip |

These clips were chosen before any SPORE run and are not used for tuning.
The same dense YOLO-World detector supplies the questions and the reference
boxes, so semantic 1.00 measures retention and re-binding, not discovery of
objects the detector missed. The outdoor clip exposed one genuine parser bug:
bare "person" was a stopword, so seven people questions returned no bindings;
the parser now recognizes bare person/people location questions, and all seven
are grounded.

The automatic Aria table is not comparable to the hand-written QA table: the
latter includes activity, counting, destination, and false-premise questions.
On the hand-written sets, SPORE scores Cook 7/10, Switch 7/8, and Play 4/4;
`main` scored Cook 8/10 and Switch 7/8. The efficiency claim is the robust
result (5–8 calls/query versus 128–150 dense calls); the accuracy claim is
not. A post-hoc frame audit found that two of Cook's three misses are silver
label errors: the cup at 19.6 s is on the shelf, not the countertop, and the
plate at 44.2 s is on the countertop, not in a bowl. Correcting only those two
labels raises the diagnostic to 9/10 (.90); the remaining miss is the
“slicing” activity question, which names the support but not the sliced
object. The audit was performed after inspecting the failures, is not an
independent annotation set, and does not replace the original .70 headline
for comparability. See `docs/research/QA_AUDIT.md`; do not tune on Cook.

### 5.2 Ablations and negative results

Unless noted, these ablations were run before the redundant crop fallback was
disabled.  Their absolute call counts are therefore higher than the current
default; the accuracy and storage trends are unaffected.

Fusion-box ablations in this subsection, and the storage/codec ablations in
Sections 5.3 and 5.8, were run with the previous mean-box fusion; their Cook
reference IoU is .692.  The current adaptive default reports .826 (Section
5.1), so those historical absolute IoU values are lower by construction, while
the direction of each effect is unchanged.

| Intervention | Effect | Decision |
|---|---|---|
| Remove context frames | Cook loc@.3 .25, IoU .246; Switch 0 / .108 | keep contexts |
| Adaptive context density | Switch loc@.3 0, IoU .087; larger store | reject |
| Prune to 3-4 views/capsule | Switch semantic .875 -> .75 | keep 5 views |
| Contact-area gate | cleaner actions but Cook .60 -> .50, Switch .875 -> .75 | revert |
| Fold short still fragments | actions 38 -> 24, precision@.2 .526 -> .792, recall .917 | keep |
| Context sweep 5 -> 1 | calls 13.7 -> 10.9, but Cook loc@.3 1.00 -> .75; Switch at 2-3 frames loc@.3 .25 | keep 5 |
| Denser sweep + prefetch | z210 IoU .768 -> .834, Play .493 -> .545, Switch flat, Cook .692 -> .560 | keep 5 +/-2 s |
| Adaptive fusion box | Cook IoU .692 -> .826, loc@.5 .75 -> 1.00; Switch/Play unchanged; representative alone drops Switch .611 -> .533, Play .475 -> .217 | keep adaptive, spread .4 |
| Adaptive context early exit | calls 13.7 -> 13.6, but Cook loc@.3 1.00 -> .75, IoU .692 -> .664 | reject |
| CLIP margin .22 | suppresses false switch console, but Cook .40 -> .30 | keep .16 |
| Count clustering | Cook cups 6 -> 2, semantic .50 -> .60 | keep |
| Colour attribute | Switch semantic .75 -> .875 | keep |
| Capsule eviction, 1,947 -> 300 | z210 44.2 -> 17.1 MB monolithic, loc unchanged | keep |
| Split index/evidence | Cook index .99 MB in compact store | keep |
| Drop view pixels, keep contexts | compact stores 25-41% smaller; all four QAs/calls unchanged | keep (dump default) |
| Drop scene thumbnails, keep embeddings | compact stores 7-24% smaller; all four QAs/calls unchanged; evidence resolves from nearest context | keep (dump default) |
| Support re-measure (opt-in) | Cook plate `shelf` → `countertop`; semantic .70 unchanged; calls 7.9 → 8.1; Switch/Play unchanged | opt-in |
| Capsule trajectory metadata | synthetic moved 7/8; untouched coin false positive; camera compensation 4–6/8 | diagnostic only |

### 5.3 Storage breakdown

Current compact split stores on disk.  The index is JSON; evidence is retained
context keyframes, with capsule view pixels and scene thumbnails omitted.

| Store | Index | Evidence | Total | Evidence/answer |
|---|---:|---:|---:|---:|---:|
| Cook | .99 MB | 2.12 MB | 3.11 MB | 66.3 KB |
| Switch | 1.29 MB | .67 MB | 1.95 MB | 34.6 KB |
| Play | 1.29 MB | 1.82 MB | 3.11 MB | 65.2 KB |
| z210 (300 caps) | 2.34 MB | 5.21 MB | 7.55 MB | 35.9 KB |

The index contains the LLM-readable structure: timestamps, boxes, labels,
contacts, actions, and provenance.  The largest index is 2.34 MB because z210
retains 300 capsules and 264 contexts; the short clips stay near 1 MB.

A single answer touches far less evidence than the store: the unique bytes
attached to its provenance chain are **66.3 KB** on Cook, **34.6 KB** on
Switch, **65.2 KB** on Play, and **35.9 KB** on z210.  These are 2.1%, 1.8%,
2.1%, and 0.5% of the corresponding compact stores.  The number is a fetch
estimate for an LLM-side reader, not a claim that decoding cost is negligible:
detector calls dominate query latency.

Capsule eviction is not a free memory knob.  Offline eviction of the Cook store
from 196 to 50 capsules preserves every answer (.70 / 1.00 / .692 on the
pre-adaptive baseline) while shrinking the serialized store 6.46 to 4.86 MB,
but calls rise 13.7 to 14.9.  On z210, 300 to 75
capsules shrinks 17.07 to 12.35 MB, yet calls rise 22.5 to 24.0 and semantic
accuracy falls .05 to .025 (one question).  Switch from 300 to 150 capsules
drops semantic .875 to .75: the console support phrase disappears because
routing selects a different context (18.2 s instead of 20.8 s), even though
localization and IoU are unchanged.  Capsule views are routing priors, not just
payload.  (Eviction sizes here are the earlier monolithic serialization;
current compact split stores are in Table 1.)  Keep the capsule count and
drop view and scene pixels instead; current compact stores retain 300-capsule
routing at 3.11 / 1.95 MB for Cook/Switch and 7.55 MB for z210.  Retained
context frames set the memory floor: 2.12 MB for Cook and 5.21 MB for z210 in
compact evidence.

Context density is not monotonic with accuracy.  In an earlier pre-WebP
no-view ablation, a 0.75 s gap gave Cook 3.48 MB / Switch 2.37 MB and Cook
loc@.3 1.00; a 1.0 s gap gave 3.37 / 2.22 MB but Cook loc@.3 .75 and Switch
.50; a 1.5 s gap gave 2.61 / 2.08 MB, Cook loc@.3 .75 and Switch .75.  The sampled keyframe phase
changes which detections survive, so saving 25-30% of context bytes is not
worth losing small static objects.  Keep `context_min_gap=0.75`.

The same phase/instance problem appears in query-time context sweep.  Reducing
from five to one frame cuts Cook calls 13.7 to 10.9, but loc@.3 falls 1.00 to
.75; on Switch, two or three frames give semantic .75 and loc@.3 .25 versus
.875/.75 at five.  The intermediate counts are worse than either endpoint
because competing same-class instances are fused into one track over a short
window.  Keep `context_sweep_frames=5`; the CLI flag is for ablation only.

Prefetching (Section 5.7) removes the detector-call cost of a denser sweep,
but not its semantic cost.  On z210, nine frames over a +/-4 s window raised
mean IoU from .768 to .834 while total calls fell 599 to 586; on Play it raised
IoU from .493 to .545 and total calls fell 73 to 60.  Switch was unchanged,
but Cook fell from .692 to .560 (semantic .70 to .60): the wider window merges
competing same-class instances, and a sharper temporal kernel did not recover
the answer.  Keep the five-frame, +/-2 s default.  Denser sweeps are an opt-in
ablation, not a safe universal default.

### 5.4 Fine-object limits

Over all 264 retained z210 contexts, YOLO-World returned zero detections for
game card, SD card, wrist strap, and comfort grip, including 1.5x and 2.6x
hand-zoomed crops (1,372+ calls). CLIP top crops for those terms have cosines
of .27-.36 and are mostly background. The z210 source is only 454x256, so the
detail needed to count these objects is absent before the detector sees it;
higher-resolution capture, not just a stronger detector, is the prerequisite.

### 5.5 Sampling rate and query-time foveal rescan

Sampling is not monotonic in accuracy.  On Cook, 4 fps is the best operating
point; 8 fps stores more keyframes but changes the temporal phase of retained
contexts, so a short held-knife interval can fall between two contexts:

| Domain | fps | Semantic | loc@.3 | loc@.5 | Mean IoU | Store | Calls/query | Dense calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cook | 2 | .60 | .60 | .60 | .632 | 6.13 MB | 8.4 | 90 |
| Cook | 4 | .70 | 1.00 | 1.00 | .826 | 6.46 MB | 7.9 | 150 |
| Cook | 8 | .40 | .80 | .40 | .524 | 6.55 MB | 7.5 | 225 |

All three rows use the current adaptive fusion and WebP views; the Store
column is the monolithic JSON serialization including view crops, not the
compact on-disk store.  Dense calls scale with the sampling rate, so the
detector-call saving per query grows at 8 fps even as accuracy falls.

A query-time **foveal rescan** can recover a short interaction without storing
every frame: when retained contexts yield no detector evidence, re-decode a
one-second window of the original video at 12 fps.  On the 8 fps Cook store,
rescan raises loc@.3 .80→1.00 and mean IoU .626→.739 at
20.3 calls/query (vs 12.7 without).  On the 4 fps Cook and Switch stores it
changes no headline metric and roughly doubles calls.  It is useful when an
object is absent from retained evidence: on Play it recovers the shoe and
raises loc@.3 .667→1.00 and mean IoU .475→.717 (semantic unchanged at 1.00) at
12.75 calls/query versus 5.0.  On the phase-shifted 3.6 fps Cook store,
rescan raises loc@.3 .50→.75 and mean IoU .371→.587 at 16.7 calls/query, but
semantic accuracy stays .40 because the missed first-touch context is not
recovered.  The table query still fails after rescan, so this is a targeted
fallback for missing objects, not a universal default; `rescan=False` remains
the default.

### 5.6 Action intervals against real annotation

The HoloAssist switch clip also ships a real 12-event interaction timeline.
SPORE ingests without those labels and records only hand-object contact
geometry.  A second consolidation pass folds short stationary fragments (same
hand, no path length, duration $\leq .8$ s) into the neighbouring action;
longer holds are preserved.  Comparing the resulting 24 merged action capsules
to the timeline:

| Temporal IoU | Recall | Precision | Timeline coverage |
|---|---:|---:|---:|
| .1 | 1.00 | .917 | .972 |
| .2 | .917 | .792 | — |
| .3 | .917 | .708 | — |
| .5 | .417 | .208 | — |

Every annotated interaction is recovered at IoU .1, and 92% at IoU .2-.3,
while 97% of annotated interaction time is covered.  The still-fragment pass
roughly halves the action count (38 to 24) and raises precision at IoU .2 from
.526 to .792 without changing any QA answer.  The action stream is still
coarser than the 12-event annotation, and the threshold was validated on one
annotated clip; it is a temporal-index improvement, not evidence that SPORE
understands verbs.  Verb naming remains future work.

A threshold sweep on the same 38-action stream checks that the gain is not a
single-point fit.  With still duration .4/.6/.8/1.0/1.2/2.5/3.0/5.0 s, the
merged action counts are 26/25/24/24/22/22/21/20, mean best IoU is
.475/.475/.488/.488/.514/.514/.510/.493, and precision at IoU .2 is
.769/.800/.792/.792/.818/.818/.810/.850; recall at IoU .2 stays .917
throughout.  The 1.2-2.5 s range is a broad plateau, and .8 s is the
conservative default.  The still-gap parameter (.15-.45 s) made no difference
on this clip, so the result depends mainly on the duration rule.

A more permissive merge that joined actions across capsule identities when
their hand boxes were spatially close (IoU $\geq .10$ or centre distance
$\leq .75\times$ the hand-box scale) collapsed the stream to 7 actions and
cut recall to .58/.25/.17/.17 at IoU .1-.5 (mean best IoU .194).  Hand
proximity is not an identity signal: different objects handled in the same
place chain together.  The primary-capsule gate is retained.

A verb probe tested whether those intervals can be named without a learned
encoder.  The 12 timeline events were matched to the nearest action by
temporal IoU, then classified with leave-one-out nearest centroids over
duration, normalised hand displacement, hand speed, and path length: **3/12**.
Dropping duration also gave 3/12.  Adding object displacement from the sparse
dense-track detections (first/last joy-con centre delta, scale change, sample
count) also gave 3/12 with unchanged predictions.  Several matched intervals
have zero object displacement, so kinematic features cannot separate grab,
hold, slide, place, insert, withdraw, and align.  A useful verb model needs
object trajectory/state recorded during ingest, not hand kinematics or
post-hoc sparse detections.  A zero-shot CLIP ViT-B/32 probe over matched
action midpoints was no better: full-context and object-crop prompts each
scored **1/12**, and predictions collapsed onto align/grab/place/insert.  CLIP
stills and hand geometry are the wrong representation for verbs; a learned
video/action encoder or object-state trajectories recorded at ingest are
required.

### 5.7 Query latency and vocabulary switching

Capsule crops are attention records, not detector inputs.  Once keyframes are
retained, running the detector again on crops is redundant: on Cook, Switch,
and Play it changed **zero answer strings**, and on z210 it changed only two
wrong timestamps.  Disabling that fallback by default cuts detector calls from
13.7 to **7.9** on Cook (-42%), 12.9 to **7.4** on Switch (-43%), 11.5 to
**5.0** on Play (-57%), and 22.5 to **12.7** on z210 (-44%), with identical
semantic, localization, and IoU numbers.  The crop path remains available for
context-less stores and as an explicit `view_binding=True` ablation.

Steady-state query latency on the Cook saved store, measured on the RTX 4060
Laptop with the detector and CLIP already resident, is **201 ms mean / 151 ms
median** across the nine non-warmup questions (7.9 detector calls per query),
down from 617 ms / 337 ms at 14.4 calls with the redundant crop fallback.
The slowest query is counting, which scans 32 contexts. The first query after
engine construction is not representative: loading YOLO-World and building the
predictor costs roughly 8-12 s once.

Open-vocabulary switching was the dominant avoidable cost. Ultralytics
`YOLOWorld.set_classes` rebuilds its CLIP text encoder on every call (~2.1 s on
this machine). SPORE caches one CLIP text embedding per label, encodes only
new labels, updates the live predictor's features in place, and avoids
invalidating the predictor. Vocabulary changes drop to **~0.11-0.14 s** after
the first swap, and per-frame detection is **~20 ms** once warm. This is a
general systems optimisation: it does not change any benchmark answer.

Repeated questions about the same moment also reuse detector output. A bounded
cache keyed by keyframe and exact prompt set serves location, colour and
activity questions from one pass. On the Switch saved store, answering all
eight questions used 110 detector calls without the cache and 97 with it (13
hits, 12% fewer calls); warm query time fell from 3.97 s to 3.33 s (16%).
Cook semantics stay at .70 and Switch at .875. The cache is implementation
transparent and is cleared per engine, so it cannot leak across clips.

Question batches admit a larger optimisation. When the vocabulary is known
before answering, `SporeQueryEngine.prefetch` runs one detector pass over every
retained context with the union of question terms and support labels; each
question then filters the superset instead of paying one prompt-specific pass
per context. On the z210 40-question set, with the redundant crop fallback
disabled, this reduced detector calls from **506 to 264** (-48%), query time
from **11.47 s to 5.37 s** (-53%; mean 287 ms to 134 ms), at the cost of a
**3.28 s** prefetch pass; session time fell from 11.47 s to **8.65 s** (-25%).
Semantic accuracy stayed at .05 and mean IoU at .768 (vs .77). The trade pays
only when the number of contexts is small relative to per-question calls: z210
has 264 contexts and 12.7 calls per question, whereas Cook has 140 contexts
and 7.9 calls per question, so prefetching there would add work. The API is
opt-in (`--batch-prefetch`); a new prefetch replaces the previous table, and
the table is released with the engine.

Extending the same pass to capsule views is not a free win. Prefetching all 989
retained view crops raises prefetch cost to 24.79 s and total calls to 1,253;
query calls fall to zero and query time to 8.56 s, but the session takes 33.4 s
versus 8.7 s with context-only prefetch. Blind view prefetch overpays because
most views are never queried; it needs query-aware selection rather than a
global vocabulary union.

Ingest remains the other cost. The 45 s Cook clip took ~25 s (225 sampled
frames, 140 keyframes) when the GPU was idle; the 257 s z210 clip takes ~298 s.
Compaction is throttled to once per second and checks box overlap before
appearance similarity, which removed the earlier quadratic blow-up. Proposal
bookkeeping is now vectorized as well: in a 20-iteration microbenchmark with 96
candidates and 200 stored descriptors, novelty lookup fell from 2.42 s to
0.011 s (~220x) and NMS from 167 ms to 57 ms (~3x). Unit tests check that both
vectorized paths match the original greedy/cosine semantics exactly.

### 5.8 Evidence codec

When retained, capsule and scene crops are stored as WebP at quality 82;
context keyframes stay JPEG.  Re-encoding or fresh ingest with WebP leaves every answer
unchanged: Cook semantic .70 / loc@.3 1.00, Switch .875 / .75, Play
1.00 / .667; on the pre-adaptive mean-box baseline Cook IoU was .692.
Monolithic stores shrink from 8.22 to 6.41 MB (Cook), 6.16 to 4.69 MB
(Switch), and 11.45 to 7.68 MB (Play), a 22-33% reduction.  With
compact split storage and scene thumbnails dropped, the Cook index is .99 MB
and its evidence blobs 2.12 MB; Switch is 1.29 / .67 MB, Play 1.29 / 1.82 MB.
The remaining context bytes
are not free to recompress: recoding context frames alone to WebP quality 80
dropped Cook semantic accuracy .70 to .50 and loc@.3 1.00 to .50.  Small
objects on the wider keyframe are codec-sensitive, so the narrower capsule
crops are the safe target.  Lowering context JPEG quality is not a useful
alternative: quality 70 saves only 6% of Cook bytes but drops semantic accuracy
.70 to .60 and mean IoU .692 to .573.

Downscaling context images is not a workaround.  Storing Cook contexts at
512 px wide and resizing them back to frame space before detection saves 13.6%
of split-store bytes (4.32 vs 5.00 MB), but drops semantic accuracy .70 to .40,
loc@.3 1.00 to .50, and mean IoU .692 to .425.  A 576 px version saves 7.9% and
still drops semantic accuracy to .40.  Because the boxes stay in frame
coordinates and the images are upscaled before detection, this is image-
information loss rather than the earlier box-scaling bug: the wide keyframe
needs its native resolution for small objects.

### 5.9 Detector capacity

A larger query-time detector does not unlock the fine objects.  Re-running the
z210 questions with YOLO-World-L (binding confidence .15) leaves semantic
accuracy at .05 (2/40), moves localisation on the single dense-detectable
object from IoU .77 to .83, and changes calls from 22.45 to 22.2.  The cost is
2.2 GB peak VRAM, roughly double the small model.  At 1280 px the large model
finds no
game card, SD card, kickstand, or power button in any of the 264 retained
contexts.  The z210 source is only 454x256, so a game card or SD card occupies
a handful of pixels; the missing detail is absent before the detector sees it.
Tiling cannot recover it: a 2x2 overlapping tile pass with 2x upsampling over
all 264 contexts produced only six detections at confidence .05, and visual
inspection showed every one was a false positive on a Joy-Con, console back,
or screen.  A direct probe of the objects named by z210's temporal and
activity questions is equally stark: across all 264 contexts at confidence
.10, YOLO-World-S returned zero detections for comfort grip, wrist straps,
game card, SD card, kickstand, and power button; only joy-con controllers
(76 detections) and the Switch console (16) were visible.  Fine-object QA is
therefore source-resolution-bound as well as detector-bound, not
retrieval-bound, and the temporal/activity questions cannot be grounded by
this capture regardless of the question parser.  A higher-resolution capture
is required before a stronger detector can help.

The same drop-in is not a free upgrade on short clips.  Holding the S-built
stores and S dense ground truth fixed, re-running only query-time detection
with YOLO-World-L at confidence .22 drops Cook semantic accuracy .70 to .20
(IoU .826 to .645), Switch .875 to .625 (loc@.3 .75 to 0), and Play loc@.3
.667 to .333 (IoU .475 to .342); Play semantic stays 1.00 because the correct
object labels are still returned, but its localization degrades.  Raising Cook
confidence to .35 or .50 makes semantic accuracy .10.  A direct 47-context probe at .20 shows what the larger model
adds -- cutting board from 1 to 42 contexts and tomato from 2 to 30 -- but it
also picks a different knife instance and supports it with "box".  Detector
recall is therefore not the only bottleneck: cross-model detections must be
co-designed with context routing and support assignment, and the dense ground
truth is still the small model.  Treat a model swap as a new system, not a
configuration change.

### 5.10 Scene inventory

Object binding answers "where is X", but not "what is on the work table": the
place is a support relation, not an object capsule.  The opt-in
`inventory_labels` path samples 12 retained contexts across the clip and
expands to 24 and then 48 contexts if the first batch finds no supported
object. It runs one detector pass with the candidate object labels plus
support labels, selects the support box, and keeps object detections whose
centre lies on that box (or whose box overlaps it).

Inventory is open-vocabulary but not vocabulary-free: it still needs a
candidate label bank.  A generic 43-label household/office bank is usable
only after two filters.  First, a detection below .50 must recur in at least
two sampled contexts; a high-confidence detection stands alone.  This
rejects one-frame false positives without erasing briefly visible real
objects that the detector is confident about.  Second, lexical aliases are
merged by label containment, and remaining detections whose boxes overlap at
IoU >= .70 are suppressed class-agnostically, keeping the higher-confidence
label.  This removes a second prompt firing on the same box.

On Switch, the generic bank now returns "joy-con on the work table" instead
of the naive bank's "joy-con, remote, phone on the work table"; "remote"
(.66) was a second label on the joy-con box, and "phone" (.36) appeared in
one frame.  The inventory question costs 12 detector calls and raises
semantic accuracy from 7/8 (.875) to 8/8 (1.00) at unchanged localisation and
IoU; the eight-question session rises from 7.4 to 8.4 calls/query.  The
benchmark reproduces the bank run with `--inventory-bank`.  The
caller-label inventory audit still scores 8/8, and Cook's caller-label
inventory still lists the six supported objects.  On Cook the generic bank
returns "cabinet, mug, bowl, toaster" for the countertop query; this is a
coarse prior, not a caption.

The filters matter: a blanket "two hits" rule removes the Switch false
positives but also drops Cook's knife and tomato, which are real but
low-frequency.  Confidence-gated persistence keeps them.  The operator also
inherits the support-box error: if the detector chooses a shelf rather than
the named countertop, the answer lists objects on the shelf.  Inventory is
therefore a grounded listing capability, not a general captioner, and the
main results table keeps the .875 Switch number without it; the 1.00 variant
is reported separately.

Support-qualified counting reuses the inventory detector with the count term
as its only candidate label, but adds two constraints: the support anchor must
match the requested place (rather than falling back to the strongest visible
support), and detections are clustered per frame so the answer is the largest
simultaneous instance count, not a union over time.  On the compact Cook
store, "how many plates are on the table?" returns "2 plates on the table" in
16 detector calls; the same question about the shelf abstains after 31 calls.
This is a query-time constraint on existing evidence, not a new perception
signal.  A zero count means no supported instance was found, not that absence
has been verified, and the count path remains opt-in through the question.

### 5.11 Support surfaces as query targets

Support surfaces already enter memory as context detections, but the object
router originally routed only object capsules.  A question such as "where is
the table?" therefore abstained even though the table had been detected
repeatedly.  The query engine now treats a routed support label as a target:
when no capsule matches, `bind()` runs the same context-fusion pass at query
time (using the last retained context when no time is given) and accepts a
track without an attributable object capsule.  The binding is marked
`support_track`, carries no capsule id, and is not given itself as a support
predicate.  Alias-aware matching maps `table` to `work table`, `desk`, and
`countertop`, so a detector that emits `desk` can answer a question phrased as
`table`.

On Play, a fresh engine previously returned "not enough evidence" for "where
is the table?"; it now answers "table at 2.0s" (confidence .514) with no extra
detector calls.  Mean calls fall from 5.0 to 4.75 while semantic (1.00), loc@.3
(.667), loc@.5 (.667), and IoU (.475) are unchanged.  The dense reference has
no table target, so this is a routing-robustness check, not a localisation
gain, and the main results table is unchanged.  The support alias set is a
small ontology, not a query-specific lookup.

The query parser also normalises common natural-language variants before term
extraction: contractions such as "where's", polite forms ("can you tell me
where the knife is"), "located" suffixes, "what is the colour/color of X",
"when was X first touched", and "where did X end up".  Eight parser tests cover
these forms.  On the saved stores the paraphrases return the same bindings as
their canonical counterparts (for example "Where's the knife?" and "Where is
the knife located?" both answer `knife on the shelf at 44.2s`), and all four
benchmark scores are unchanged.  This is query-interface robustness, not a
perception gain; by default the plate destination still returns shelf because
the bowl is not detected.

A trailing spatial qualifier ("on/at/in the table", "on the shelf") is
extracted for non-count questions and filters bindings by the detector's
support aliases (table/work table/desk/countertop); unknown surfaces such as
"on the left" are ignored rather than guessed.  Unit tests cover extraction,
alias matching, and rejection of a cup on the wrong surface.  On the saved
`debug_cook` store, "plate on the table" returns `countertop` and "plate on the
shelf" abstains.  This constrains an existing support label; it is not a new
perception signal.

Explicit spatial relations ("next to", "near", "beside", "left/right of",
"above/below") are parsed into a target and anchor.  The anchor is bound
separately, then target bindings are filtered by frame-relative box geometry:
the shortest edge gap relative to the larger object, with a side check for
directional relations.  This is a heuristic query constraint, not calibrated
3-D reasoning.  Unit tests cover parsing and synthetic geometry, and a saved
Cook store smoke test returns "cup on the shelf at 14.0 s (next to the plate)";
there is no benchmark claim and "What is next to the cup?" is not handled.

**Support re-measurement (opt-in).** The target and support prompts compete for
detector capacity: on the Cook plate frame the fused answer retained a distant
shelf box while a support-only pass found the countertop underneath the plate.
`--support-remeasure` triggers only when the selected support box has IoU < .02
with the object and its centre is more than 1.5× the object's reach away; it
then runs one support-only pass on the nearest retained context and overrides
only if a support label is found.  The plate changes from `shelf` to
`countertop`, semantic stays .70 (the QA expects `bowl`), and mean calls rise
7.9 → 8.1; Switch with inventory and Play are unchanged.  This repairs the
support phrase, not the destination, and is validated on one clip, so it stays
opt-in rather than entering the default result table.

### 5.12 Detector-free scene recall (exploratory, opt-in)

Object capsules answer "where is X"; scene capsules can answer a complementary
question: "when was X visible?"  `SporeQueryEngine.scene_recall` cosine-scores
a text embedding against the retained `SceneCapsule` embeddings and returns
the top frames.  The `when did I see X` / `when was X visible` parser routes
explicit visibility questions here; touch and pickup questions stay on the
object path.  The operator loads no detector and uses no vocabulary.

On the 60 s outdoor `aria_walk_60s` clip, ingest produced 45 scenes, 63
contexts, and 300 capsules (7.7 MB store).  Against eight prompts whose time
windows were chosen from a contact sheet before scoring, the six-prompt
ensemble below reached top-1 **7/8** and top-3 **8/8**.  Two prompts (`trees`,
`path`) are visible for the whole clip, so the informative subset is **5/6** at
top-1: stairs, person, building, cup, and the painted "NO PARKING" curb sign
(30.2 s) succeed; a glass entrance door is ranked first at 59.4 s but is still
in the top-3 at 8.6 s.  The detector is never loaded; a new term costs six
cached text encodes and no image or storage work.

The prompt frame matters.  A bare `{term}` scored AUC .719 and top-1 6/8;
individual generic templates ranged from .719 to .875 AUC, but the
highest-AUC template (`a scene containing {term}`, .875) retrieved only 5/8 at
top-1.  Averaging six generic variants (bare term, photo, close-up,
first-person, scene-containing, view) gave the best top-1, **7/8**, at AUC
**0.823**.  A 3×3 tile max-pool also reached .875 AUC but only 6/8 top-1 and
would require nine scene embeddings per keyframe, so it was rejected.  The
ensemble is a retrieval improvement, not a storage trade.

The more important result is calibration.  A probe with twelve absent terms
(elephant, kitchen, swimming pool, toaster, laptop, bicycle, dog, beach,
office, car, train station, basketball court) produced top-1 scores of
.189-.275.  **All twelve** exceeded the .15 gate and nine exceeded .20,
overlapping the successful present terms (.237-.319).  The pairwise AUC for
present versus absent top-1 scores is **0.823**, up from .719 for the bare
term, but still insufficient to decide presence.  Z-score, margin-over-mean,
margin-over-median, ratio, temporal-concentration, and mean-centred-embedding
probes did not help; the z-score variant fell to .438 AUC.  Absolute CLIP
similarity therefore cannot verify absence: a threshold that suppresses absent
terms also suppresses most real ones.  Scene recall is a **ranking primitive
for a term already known to be present**, not an open-ended verifier.  It is
consequently disabled by default (`scene_recall=False`), and the
natural-language visibility path requires an external check before it can be
treated as an answer.

The remaining failure mode is resolution and semantics: global CLIP embeddings
capture large scene structure but not an ambiguous entrance.  OCR on raw
frames did not recover the curb text (Tesseract psm 11 returned noise;
perspective crop/rectification would be needed), so scene-text memory is
future work.  This is a place-memory retrieval tool, not a replacement for
object binding, and it is not included in the main QA table.

### 5.13 Detector-only versus CLIP fallback

The hybrid answer path can recover an object from a CLIP-scored capsule view
when the query-time detector does not fire.  This is useful for objects at the
edge of the open-vocabulary detector's vocabulary, but it changes what a
semantic score means: an answer can be supported by a visual crop rather than
a detector box.  To measure the contribution, the three short clips were
re-run with `--mode detector`, which disables the CLIP binding fallback while
keeping context binding, temporal scans, counting, and inventory unchanged.
The detector-only runs used the same saved stores and QA sets.

| Domain | Detector-only semantic | Hybrid semantic | Difference | Detector-only loc@.3 / IoU | Detector-only calls/query |
|---|---:|---:|---:|---:|---:|
| Cook 45 s | .50 | .70 | +.20 | 1.00 / .825 | 7.7 |
| Switch 34 s | .75 | .875 | +.125 | .75 / .611 | 8.0 |
| Play 45 s | .75 | 1.00 | +.25 | .667 / .443 | 4.5 |

The four recovered answers are Cook's rice cooker and cutting board, the
Switch console, and the Play shoe.  In each case the detector-only run
abstains or returns no binding, while the hybrid run attaches a CLIP-scored
capsule view.  The four answers are semantically correct on these clips, but
the sample is small; CLIP fallback is a recall mechanism, not independent
evidence that the label is right.

Localisation is nearly unchanged on Cook and Switch and slightly lower on
Play (mean IoU .475 -> .443), so the fallback mainly adds recall.  Call counts
are not a clean comparison here because the fallback changes routing; they
range from 4.5 to 8.0 calls/query, still far below the 128-150 dense passes.
The main results table keeps the hybrid default because the fallback is part
of the deployed query path.  Papers using these numbers should report the
detector-only row as the more conservative grounding baseline.

#### 5.13.1 Query-time synonym probe (opt-in)

Open-vocabulary detectors sometimes name an object only under a neighbouring
label: YOLO-World-S often calls the Cook rice cooker an ``instant pot``.  An
opt-in `synonym_binding` path samples up to 32 retained contexts across the
whole store, including both endpoints, requires the alias in at least two, and
requires a CLIP cosine of at least .22 between the crop and the asked term.
The detector receives the term and aliases at a **.22 detector floor** (the
global floor is .30); support labels are applied in a second pass on the
winning frame, because adding them to the synonym prompt suppresses the alias.
A resulting binding has provenance `synonym_track` and no capsule id, so it is
visible as a weaker source.

On Cook detector-only, the refined probe raises semantic from .50 to **.70**
by grounding both the rice cooker (confidence .49) and the cutting board
(.28) with countertop support, at 14.3 detector calls/query.  The hybrid run is
unchanged at .70 with 7.9 calls because CLIP already grounds both objects.
Clean remains **0/6**, Play remains .75, and Switch remains .75 in the
no-bank check; no cutting-board or rice-cooker alias hits appeared in 36
sampled clean/play/walk contexts.  The gain is a detector-only diagnostic, not
a headline improvement.  The .22 floor and whole-store sampling were chosen
after inspecting Cook, so this is a post-hoc probe rather than a
preregistered generalisation result.

The probe also exposed a property of the detector that matters beyond this
feature: YOLO-World scores are **not compositional with respect to the prompt
set**.  A controlled 32-context ablation on Cook gives cutting-board hits of
0 for the term alone, 1 for term+aliases, 0 with support labels, 2 with a
five-label calibration bank, and 2 with five random labels.  Five independent
3-label banks (``laptop/book/shoe``, ``bottle/plant/chair``,
``car/tree/building``, ``phone/keys/bag``, ``remote/monitor/cable``) each
produced 2 hits at .30--.44; ``object/item/thing`` also produced 2, colour
words 4, and shape words 1.  Rice-cooker hits were 17 with aliases alone, 16
with support labels, and 14 with the calibration bank.  The bank is therefore
not semantically special, and support labels are the specific failure.  A
threshold sweep isolated the mechanism: alias-only hits rose from 5/32 at .30
to 14/32 at .20; the shipped alias-only .22 run reproduced .70, and .25 fell
to .60.  The bank was a proxy for a lower detection floor and is not used
in the shipped path.  Adding an alias can still suppress a detection instead of
adding one, so query-time vocabulary expansion stays opt-in and diagnostic.
Mechanistically, the shift is architectural: YOLO-World-v2's `WorldModel` has
four text-conditioned `C2fAttn` layers, so a prompt set changes image features
as well as class weights.  On one Cook frame the target text embedding was
identical while the target score moved from .146 (term alone) to .343 (term
plus the calibration bank); resetting the predictor reproduced the scores and
NMS was not involved.  The prompt set is therefore part of the visual
computation, not a removable post-processing bias; the .22 floor is a pragmatic
workaround.

### 5.14 Held-out human QA: eating domain

The automatic held-out questions in Section 4.4 are generated from dense
detector tracks.  To test whether the system answers independently written
questions, a six-question QA set was annotated from visual inspection of the
45 s eating clip before the first run on that clip
(`data/qa/aria_eat_0_45s.json`, committed as `ec501bb` before evaluation).
The clip contains three people at a dining table, plates, pink/orange cups, a
wall-mounted television, and a window with blinds.

| Question | Expected | Answer | IoU | Outcome |
|---|---|---|---:|---|
| Where is the table? | table | `table at 20.0s` | .807 | pass, support track |
| Where is the cup? | table | `cup on the table (countertop) at 19.2s` | .772 | pass |
| Where is the plate? | table | `plate on the desk (work table) at 20.0s` | .238 | wrong support; semantic matcher accepts “table” inside “work table” |
| What colour is the cup? | red/orange | `cup is red at 19.2s` | .772 | pass |
| Where is the TV? | wall | `tv on the desk (work table) at 20.0s` | .609 | object detected, support wrong |
| Where is the window? | wall | `window on the table (countertop) at 19.6s` | .000 | CLIP fallback, no dense target |

The run answers four of six questions under the lenient semantic matcher
(.667), with loc@.30/.50 .80, mean IoU .64, 4.5 detector calls per query
(27 total vs 150 dense), 30.6 s ingest, a 5.24 MB in-memory store, and 1.34 GB
peak VRAM.  Human-judged accuracy is **3/6 (.50)**: the plate answer names a
desk rather than the dining table, and only the lenient substring check makes
it count.  This is a useful negative result about the metric as well as the
system: semantic accuracy and grounded support attribution can disagree.

The table query exercises the support-surface path from Section 5.11 and is
the strongest result.  The cup and colour answers are grounded by a context
track.  The TV is the informative failure: the detector finds it with IoU
.609, but the support vocabulary contains table/desk/shelf/floor and no
`wall`, so the relation is forced onto a nearby desk.  The window failure is
different: no dense detection exists, and the CLIP fallback invents a
`window on the table` binding.  Object memory transfers to this held-out
room; the spatial-support ontology and the CLIP fallback do not yet transfer
with it.  With six questions from one clip these numbers are descriptive, not
a benchmark estimate, and the questions were not tuned after the run.

A follow-up tested whether the failure was just a missing support label.  Six
questions were added for the held-out living-room clip `aria_clean_0_45s`
(committed as `c85be76` before the change).  The baseline scored **0/6**: the
TV was supported by a shelf, the sofa and chair by a desk, and the window
abstained.  Adding `wall` to `_SUPPORT_LABELS` raised that to only **2/6**:
the sofa and chair moved to `floor`, but the TV still used the shelf and the
window still abstained.  More importantly, Cook semantic dropped **.70→.60**
and cup counting went **2→1** (IoU .826→.792).  The change was reverted.  A
support label alone does not fix support selection, and the mixed result is
not worth a regression on the established QA.  `wall` support should be
revisited only with a place/support-selection model that can choose between a
nearby shelf, floor, and wall, and it must be tested on a separate clip.

Two Cook questions remain detector-bound.  A generic 46-label bank found no
`tomato` detection during the slicing interval (10.5--14.5 s), although it
found tomatoes elsewhere; the benchmark's `tomatoes` answer is a CLIP
fallback and cannot be grounded by a tool+nearby-object operator.  At 44.2 s,
the final plate context, a YOLO-World-S probe found shelf, two plates,
toaster, knife, and countertop but no bowl; a low-confidence bowl on
YOLO-World-L overlapped the cup, not the plate.  The destination question
(`plate -> bowl`) is therefore blocked by detector/support labels rather than
by query routing, and is not counted as a solved capability.

### 5.15 Optional semantic-segmentation support head

The negative wall-label result above isolates the failure: the detector can find
an object, but it cannot reliably name the background surface behind or below
it.  A small ADE20K SegFormer-B0 (3.75 M parameters, 150 classes) supplies
dense `wall`/`floor`/`table`/`shelf` labels.  It is **opt-in**
(`surface_support=True`, `--surface-support`) because it adds a model
dependency and a query-time forward pass; the default SPORE path is unchanged.

The rule is deliberately conservative.  It overrides only three cases:
wall-mounted objects (TV, monitor, window, painting) with wall fraction
>= .25; furniture currently on a desk/shelf with floor fraction >= .08; and
tabletop objects currently on a desk/shelf with table fraction >= .35.  A
specific horizontal support is never replaced by a different horizontal
support, and support-track, action, counting, scene, and inventory bindings are
skipped.  This prevents the kitchen `countertop -> shelf` regression that a
naive mask override would cause.

| Clip | Baseline semantic | Surface semantic | loc@.30 | IoU | Calls/query |
|---|---:|---:|---:|---:|---:|
| clean (held-out) | 0/6 | **3/6** | 1.00 | .762 | 3.33 |
| eat (held-out) | 4/6 lenient, 3/6 human | **6/6** | .80 | .64 | 4.5 |
| play_3 (held-out) | 2/6 lenient, 1/6 human | **4/6 lenient, 3/6 human** | 1.00 | .573 | 4.0 |
| Cook | .70 | .70 | 1.00 | .826 | 7.9 |
| Switch (inventory) | 1.00 | 1.00 | .75 | .611 | 8.38 |
| Play (original) | 1.00 | 1.00 | .667 | .475 | 4.75 |

On the eating clip the surface head fixes the two failures that motivated it:
the plate becomes `plate on the table` and the window becomes `window on the
wall`; the TV, cup, and table answers remain correct.  On the clean clip it
fixes TV→wall, sofa→floor, and chair→floor, but the table
question still answers via the support track (expected “floor”), the window has
no object detection, and the sofa colour is wrong.  Cook, Switch, and the
original Play clip are unchanged.

A new held-out social clip (`play_3`) is mixed.  The head fixes
sofa/chair→floor and window→wall, but changes a media-console TV from `shelf`
to `wall`; the TV is truncated at the left frame edge, and its black console is
not segmented, so the wall fraction dominates.  It also leaves the game
box (detected as `book`) on a desk because the table fraction below the box is
only .045.  Lenient semantic is 2/6→4/6 and human-judged 1/6→3/6, with the TV
as a real regression.  This is a limitation of using dense wall/floor labels
around truncated objects, not a row to tune.

The cost is measurable: peak VRAM rises from 1.34 GB to about 1.52 GB on the
eating clip, and mean query time rises by roughly 0.2–0.5 s depending on how
many bindings need a mask.  With three held-out clips and five to six questions
each, these are descriptive results, not a benchmark estimate.  The clean
table ambiguity also shows that “where is the table?” is not consistently a
support-target or an object-location question; do not tune that row.

### 5.16 Held-out outdoor transfer and open-world fallback

A five-question human QA set was written for the 45 s outdoor campus clip
(`aria_walk_0_45s`: person, shirt colour, first appearance, people count, car)
and committed as `2b61849` before the first run.  The baseline is a clear
negative: **0/5 semantic**, 26.4 s ingest, 279 capsules, 5.59 MB store, 70
detector calls (14/query), loc@.30 1.00 on the one dense target, mean IoU
.661.  All five answers abstained.

The diagnosis is more useful than the score.  The dense detector has no person
target in this clip, and the query detector also misses the person at 24.0 s;
the car is detected at 8.0 s (IoU .661) but has no support route because the
support ontology is indoor-only.  The parser also treats `"person's shirt"` as
one object term and extracts `"first see"` from the first-appearance question,
so two questions never reach the right object.  People counting returns 2
rather than the annotated 3.

An opt-in `context_fallback` path now binds an unrouted object directly from
retained keyframes.  A post-hoc rerun on the same store, combining that
fallback with a road/sidewalk surface rule (road fraction >=.35) and two
parser fixes, reaches **2/5 semantic** (person 24.0 s, car 8.0 s), loc@.30/.50
.75/.75, mean IoU .614, 8.4 detector calls/query.  The shirt colour is still
blue instead of green/teal, first appearance is returned as 0.8 s instead of
24.0 s, and counting returns 2 instead of 3.

Because the parser changes and outdoor rule were written after inspecting
this five-question set, the 2/5 is a **post-hoc diagnostic, not a clean
held-out estimate**.  A second 60 s outdoor clip (`aria_walk_60s`, five-question
QA committed as `4af714c` before its first run) did not replicate the result:
the baseline and the fallback+surface run both score **0/5**.  The person is
detected at 54.2 s but receives no support because the stairs do not satisfy
the road-fraction rule; the cup and sign are never detected; first appearance
is 0.0 s and the people count is 2 instead of 1.  Outdoor support is therefore
a post-hoc diagnostic, not a general capability.  The fallback and surface head
are opt-in (`--context-fallback`, `--surface-support`) and are not part of the
headline table.

### 5.17 Presence, absence, and state-at-time calibration

The system has no absence verifier: a zero count and a failed scan are both
reported as "not enough evidence".  The scene-recall probe already showed that
absolute CLIP scores do not separate present from absent terms.  This experiment
measures the detector-side version of the same gap on a fifth, unseen Aria
window (`eat_1`, 30--75 s), with a 26-term probe set committed before the first
ingest.  Fourteen terms were annotated present (with coarse visibility
intervals) and twelve absent by inspecting frames without consulting the
detector; the scan then covered every one of the 47 retained contexts at a .05
detector floor, applying .22/.30/.40/.50 post hoc.  One label error (a
wall-mounted TV marked absent) was found afterwards and is audited separately.

At the query-time floor (.22), **10/14 present terms are found somewhere and
7/12 absent terms are clean**; max-confidence AUC is **.685**.  The split by
scale is 6/7 for background appliances and 5/8 for tabletop objects.  The four
missed present terms are `glass` (the human name for the `cup` detections),
`window` (max .08), `pitcher` and `fork` (max .05/.14, the latter visible for
only 2.5 s).  The five absent terms that receive detections are not noise: the
best boxes are a `mug` at .77 on a drinking glass, a `bottle` at .62 on the same
kind of glass, a `bowl` at .60 on a plate of chips, and a `television` at .91 on
a real TV (the label error); the fifth is a low-confidence `spoon` box.  The
dominant absence failure is category substitution by a prompt-conditioned
detector, not random hallucination; the clean terms are those with no
confusable object in the scene, not terms the detector verified as absent.

More contexts do not fix it.  Averaging over evenly spaced phases:

| contexts sampled | false negative (present, no hit) | false positive (absent, hit) | per-context sensitivity |
|---:|---:|---:|---:|
| 4 | .351 | .364 | .666 |
| 12 | .333 | .361 | .663 |
| 24 | .286 | .333 | .658 |
| 48 (all) | .286 | .417 | .667 |

A 12x larger scan moves false negatives from .351 to .286 and leaves false
positives at .33--.42; per-context sensitivity is flat at .66.  Exhaustive
scanning is cheap -- 1,222 detector calls in 13.5 s -- but the limiting factor
is whether the detector grounds the term at all, not how many contexts are
inspected.

The shipped query path is not a negative test.  On the same 26 terms,
detector-only mode abstains on 5/14 present terms (including the table) and
answers 4/12 absent terms; hybrid mode abstains on only 2/14 present terms but
answers **8/12** absent terms, with the CLIP fallback supplying confident
locations such as `laptop on the shelf`.  Support attribution on this clip is
degenerate: of the 13 detector-mode answers, nine carry a support label and
eight say `shelf`, including `person on the shelf`, `refrigerator on the shelf`
and `microwave on the shelf`.  The kitchen cabinets behind the subjects overlap
them in 2-D, so `_support_with_box` prefers the background surface; the dining
table is detected in the raw scan (34/47 contexts, max .57) but `where is the
table?` abstains because the term is routed as a support target.  This
replicates the clean-clip table ambiguity on a second unseen clip.

State-at-time questions follow from the same weakness.  `where is the cup at
24 s?` finds the cup but reports `shelf` instead of `table`; `where is the
pitcher at 8 s?` and `where is the fork at 0 s?` abstain although both are
visibly held in hand.  Found/abstained matches 3/5, and the only non-trivial
support check is wrong.  A "held" state is not represented in the answer path,
so state questions cannot be answered reliably yet.

The annotation audit changes one absent label to present: 11/15 present terms
found, 7/11 absent terms clean (false-negative .267, detector mode 3/11 absent
answered, hybrid 7/11).  The pre-registered numbers remain the headline; the
audited numbers are a diagnostic.

A post-hoc fixed-label check isolates the cause.  The same 20 terms that exist
in the COCO class list were scanned once with YOLOv8-S (80 classes, 47
contexts).  At .50 it answers 8/10 present and leaves **10/10 absent terms
clean**, while YOLO-World-S at .50 leaves 8/10 clean and still fires `bowl`
(.59) and `bottle` (.62) on the plate and glasses.  COCO also finds `sandwich`
in 47/47 contexts (max .82) and `dining table` in 47/47 (max .89), versus 1/47
(.31) and 34/47 (.57) for the world model.  The cost is coverage: six probes
(`plate`, `napkin`, `cabinet`, `window`, `pitcher`, `mug`) have no COCO class,
and `glass`/`fork` are still missed.  This suggests a two-detector design --
fixed-label for negative claims, open-vocabulary for exploration -- rather than
tuning the world model's prompt thresholds.

A held-out test tempers that design.  The same verifier (threshold .50 fixed
before the run) and 26-term bank were run on a seventh unseen dining window,
`eat_2`.  On the 20 covered terms it makes **0 false presences on 9/9 absent
terms** but recalls only 8/11 present terms (`oven` .36, `bottle` .48,
`television` .33).  Lowering the floor to .25 recovers all 11 present terms but
introduces two false presences (`fork` .41, `knife` .32).  On the same terms
YOLO-World-S finds 10/11 present and 7/9 absent clean at .22, and 8/11 and 9/9
at .50: the fixed-label path does not dominate at matched precision.  What
transfers is the existence of a clean high-precision point and much stronger
recall on unambiguous classes (`sandwich` 30/47 vs 5/47, `table` 47/47 vs
42/47); what does not is calibrated confidence across classes, and coverage --
`plate`, the most common object, has no COCO class at all.  The practical
direction is therefore a wider fixed label bank with per-class calibration or a
two-band verdict, not a global threshold on an 80-class detector.

A second held-out window (`eat_3`, a living/dining area with a sofa and hutch)
validates the L backbone.  On its six covered present and fourteen covered
absent terms the verifier at .50 scores **TP 6, FP 2, FN 0, TN 12**: perfect
recall on covered terms, with two confident look-alike false presences (a plate
of chips as `bowl` at .73; the dark panel between window blinds as `television`
at .70).  The world detector on the same terms scores 5/6 present and 9/14
clean at .22.

An outdoor window (`walk_1`) tests a new domain with **26/26 COCO coverage**:
four terms are present (`person`, `car`, `fire hydrant`, `cup`) and 22 are
absent.  The verifier at .50 scores **TP 4, FP 1, FN 0, TN 21** (precision
.80, recall 1.0, false-presence .045) and 5/5 at-time; its only false presence
is a `motorcycle` at .54 on the companion's plaid forearm and cup at the
frame edge.  The world detector finds all four present terms but makes four
false presences (`bicycle` .55 on a signpost, `bottle` .57 on the cup,
`motorcycle` .27, `backpack` .40).  Pooled over the three held-out windows
(21 present / 45 absent term checks), YOLOv8-L at .50 reaches precision
**.870**, recall **.952** and a false-presence rate **.067**, against
.633/.905/.244 for YOLO-World-S at .22.  Fixed-label detection is therefore
the stronger negative substrate across domains, but the remaining errors are
confident look-alikes (plate->`bowl`, window->`television`) and a frame-edge
fragment (`motorcycle`), and the eat banks still cannot represent `plate` at
all.  The honest product rule remains "not observed by <detector> in N
contexts", with the per-class error rate attached.

A post-hoc crop check asked whether CLIP similarity can veto the confident
look-alikes: crop the box, score it against the term and confusable
competitors, and treat a negative margin as a veto.  It fails.  On `eat_3` the
lowest true-positive margin (.012) is below the highest false-positive margin
(.046, the dark window still preferred over `window`/`picture frame`), and on
`eat_2` three true positives (`sandwich`, `refrigerator`, `microwave`) prefer a
competitor prompt.  Absolute CLIP similarity is not calibrated for presence
even on a tight crop, so the veto needs a geometric cue (screen bezel,
blinds) or a classifier trained for the specific confusion.

A border-contact guard for the `walk_1` partial-person false presence also
fails: all three false presences touch a frame border, but so do 7 of the 20
true positives across the three windows, and no box-area or confidence
threshold separates them.  Fragment rejection needs pose or segmentation
evidence, not box geometry.

A 5 fps scan over the source video separates the two miss types.  It recovers
the `eat_2` `oven` (max .35 over 47 contexts, .65 in 4 dense frames), so that
miss was sampling, not detector capability.  But it also turns one-frame
look-alikes into confident false presences in every clip (`fork` .59 on
`eat_2`, `phone` .68 on `eat_3`, `bench` .70 on `walk_1`), and no persistence
rule (two or three dense-frame hits) separates the recovered oven from them.
Context spacing is thus a useful temporal persistence filter, not only a
compute saving.

The practical conclusion is that a negative
answer must be expressed as "the query detector found no X in N retained
contexts", with the measured error rates attached, not as a fact about the
world.  Full protocol, tables and threats are in
[`ABSENCE.md`](ABSENCE.md).

### 5.18 Grounded presence and state answers (opt-in)

The absence study measures what the detector can see; it does not give the
query path a way to answer "is the toaster still on the counter?".  A new
opt-in path (`state_queries=True`) parses explicit presence, persistence and
movement questions and returns a verdict (`present`, `moved`, `stayed`,
`not_observed`, `unknown`) with a timestamp, support and citations.  A negative
verdict is always `not_observed`; it never asserts absence.

The probe set was written before the first run on a sixth unseen Aria window
(`cook_0`, 50--95 s): 19 questions (6 positive presence, 6 absent-object
presence, 4 persistence, 3 movement), with labels from visual frame inspection
independent of the query detector.  The clip is a stable kitchen counter with a
toaster, rice cooker, plates, knife, cutting board and a glass cabinet of mugs.
Absent controls are a kettle, blender, laptop, hammer, toothbrush and basketball,
none visible in the clip.  The probe file was committed with the analysis rather
than before the run, so by the strict standard of Section 5.17 this result is
protocol-defined but **post-hoc**; the `play_2` replication is committed before
its first run and is the pre-registered check.

| mode | scored | correct | false presence (absent probes) | missed presence (positive probes) |
|---|---:|---:|---:|---:|
| state (opt-in) | 19 | **16 (0.842)** | **0/6** | 3/10 |
| default binding | 12 | 11 (0.917) | 0/6 | 1/6 |

The default score covers only the 12 presence questions and counts a
non-abstained location string with the right support as a pass; it cannot
represent "still" or "moved", and it has no negative verdict.  The state path
answers all 19 explicitly.  The three misses are detector-bound: the rice
cooker is detected once at .32 and correctly rejected by the two-observation
rule (a competing bank calls the same box `toaster` at .57), the cutting board
is never detected, and the rice cooker is still missed at the end.

A post-hoc transfer check on the earlier dining-room window (`eat_0`, nine
questions) reproduces the verdict behaviour but not the support attribution:

| clip | questions | lenient | strict support | false presence |
|---|---:|---:|---:|---:|
| `cook_0` (protocol-defined) | 19 | 16/19 (.842) | 16/19 (.842) | 0/6 |
| `eat_0` (post-hoc) | 9 | 9/9 (1.000) | 6/9 (.667) | 0/4 |
| `play_2` (pre-registered) | 14 | 5/14 (.357) | 5/14 (.357) | 0/5 |
| `play_0` (pre-registered, surface head) | 12 | 5/12 (.417) | 5/12 (.417) | **1/5** |
| `play_1` (pre-registered, surface + veto) | 13 | 7/13 (.538) | 7/13 (.538) | 0/5 |
| `play_1` (post-hoc, veto off) | 13 | 8/13 (.615) | 8/13 (.615) | 0/5 |
| `play_3` (pre-registered, surface) | 13 | 8/13 (.615) | 8/13 (.615) | **1/5** |
| `play_3` (post-hoc veto) | 13 | 9/13 (.692) | 9/13 (.692) | 0/5 |
| `clean_0` (pre-registered, surface) | 13 | 11/13 (.846) | 10/13 (.769) | 0/5 |

The state path correctly withholds every absent object on the table (laptop,
hammer, fork, bottle), while the default binding path answers the bottle
question.  The three strict-support failures are all the dining table being
called `desk` in the clip-level scan; the end-of-clip `still` questions land on
frames where it is called `table`.  This is the support-selection failure of
Section 5.17, not a new one, and it is why the strict column is reported next to
the lenient one.

The pre-registered `play_2` replication is the boundary case.  The probe file
and manifest entry were committed before the first ingest.  All five absent
probes are answered correctly, but **every one of the seven positive probes is
missed**: the living room's floor is never detected as a support, the round
coffee table is usually labelled `desk`, the sofa and chair are detected but
supported by `desk`, the basket is supported by its own label, and the orange
game box is never detected at all.  Positive recall therefore depends on the
support detector emitting the scene's surfaces, not just on the object
detector.  The state path is a tabletop/kitchen operator, not a general state
tracker, until the support ontology and detector cover the room.

Post hoc, an opt-in ADE20K surface head (`state_surface_support=True`) fills a
missing support when the box detector cannot name it.  It repairs *where*, not
*what*: on `eat_0` the dining table changes from `desk` to `table` and the
state result becomes 9/9 strict (from 6/9); on `play_2` the sofa and chair get
`floor` and the score rises from 5/14 to 7/14 with 0/5 false presences; `cook_0`
is unchanged at 16/19.  The remaining `play_2` misses are object-side: the
orange box is never detected, the book has one low-confidence hit, and the
basket supports itself.  The head adds one cached segmentation per scanned
context (about +0.2--0.3 s/query and +0.18 GB peak VRAM), so it is not a
default and does not change the pre-registered number.

Those gains did **not** replicate in the pre-registered `play_0` test, where
the surface head was part of the committed run configuration.  The result is
5/12 with **1/5 false presence** (a low-confidence cup hallucination on the
desk) and a false move (sofa); the box and blanket are never detected, and the
sofa's support flips between `desk` and `floor` across frames.  The head is not
a validated fix for living-room state answers; it is a diagnostic that can
repair a support label when the object detector is already correct.

Post hoc, a fixed-label COCO veto (`.50`, applied only to presence questions)
removes that cup false presence: `play_0` becomes 6/12 with **0/5 false
presence**, `still_sofa` is preserved, and `cook_0`/`eat_0` are unchanged.  The
false move remains, because the veto checks object presence, not surface
consistency.  This is a post-hoc mechanism check; the pre-registered `play_1`
test is the clean evaluation.

The pre-registered test does **not** replicate the gain.  On `play_1` the
surface-head + veto configuration scores 7/13 with 0/5 false presence, while the
same configuration without the veto scores 8/13 with 0/5: the open-vocabulary
path already withholds all five absent probes, so the veto has no false
presence to remove and its only measurable effect is to downgrade a true
`chair` because COCO YOLOv8-S misses it.  The `play_0` cup removal is therefore a single
post-hoc observation, not a validated safety layer.  The veto is a precision
prior whose recall is bounded by the fixed-label detector, and it remains off
by default; a two-detector design may still be viable for **negative** claims,
but this test does not establish it.

One correctness fix did add recall without changing a threshold: `box` and
`basket` are both object terms and support labels, so the engine could place a
basket "on the basket".  Excluding the queried object's own class from its
support candidates recovers `presence_basket` on `play_2` (7/14 -> 8/14 with
the surface head) and leaves `play_1`, `cook_0` and `eat_0` unchanged; the box
still has no non-self support, so this is a bug fix rather than a recall
mechanism.

Nor did the soft-object floor override generalise to a large area rug.  The
pre-registered `play_3` test (surface head, no veto) scores 8/13 with **1/5
false presence**: the detector finds the rug 14 times at .31-.48, but the
surface head's floor fraction in the bands around the rug box is only .15-.30,
below the .35 override, because the bands include the surrounding furniture and
walls; `still_rug` has no evidence at 40 s and the box is detected twice without
support.  Post hoc, the fixed veto removes the cup false presence on `play_3`
(9/13, 0/5) without losing a positive, but the pre-registered `play_1` test
remains negative, so the veto's benefit is clip-dependent rather than a
replicated mechanism.

The same soft-floor rule did fire on a second, different living room.  The
pre-registered `clean_0` test scores **11/13 with 0/5 false presence**
(**10/13 strict**): the rug, sofa and armchair are on `floor`, the blue book is
on the coffee table (called `desk`, accepted leniently), and `still_sofa`
passes.  The rule is therefore scene-dependent rather than wrong: the floor
fraction in the contact bands is high enough here, but not on `play_3`'s rug.
The remaining failures are temporal: `still_rug` has no late detection and
`moved_rug` is a false move from support flipping.  Presence is the strongest
part of the state path; persistence and motion are not.  Post hoc, the fixed
veto is neutral on `clean_0` (11/13, 0/5): no false presence to remove and no
covered true positive lost, reinforcing that the veto is a clip-dependent
precision prior, not a safety layer.

Two mechanisms are doing the work.  First, a **competing-label check**: the
target-only prompt scored a toaster as a `kettle` at .51; re-running the same
crop with a generic 43-label bank puts `toaster` at .50 and `kettle` at .35, so
the answer is downgraded to "ambiguous evidence: toaster outscores kettle".
Without the check the path scores 15/19 with **1/6** false presences; with it,
16/19 with **0/6**.  True positives survive the same pass (`toaster` .60,
`plate` .75, `knife` .40, `mug` .70).  This is the query-path counterpart of the
prompt-set effect in Section 5.13: the detector's text-conditioned layers make a
target-only prompt poorly calibrated, and a competing pass exposes the
confusion.  Second, **support-under geometry**: the original 2-D containment
rule assigned a shelf above the toaster as its support, producing a false
`moved` answer.  A support is now accepted only if it contains the object centre
or lies below it.  This is the same failure mode as `person on the shelf` in
Section 5.17, but here the geometric rule is enough when the correct surface is
detected somewhere nearby.

The cost is explicit: 525 detector calls for 19 questions (27.6/query) versus
71 (3.7/query) for the default binding path, mean latency 0.43 s versus 0.19 s,
plus one verification call per positive answer.  The path is opt-in and does
not change any existing benchmark.  The `cook_0` result is one clip and 19
questions, annotated with vision-assistant assistance, so its 0/6
false-presence figure is a bounded safety result on that clip, not an absence
guarantee.  Full protocol and threats are in [`STATE.md`](STATE.md).

SPORE shows that **retained full context**, not better crops, is the dominant
factor for late-binding localisation. Capsule crops alone are too tight and too
occluded; the same detector on a retained keyframe recovers objects that are
invisible in the crop. The second factor is cross-frame fusion: two joy-cons
produce identical text queries, and only temporal association and geometric
mean scoring reliably pick a consistent instance.

Storage remains evidence-heavy. The compact index solves the LLM-readability
problem, but evidence bytes still scale with clip length; after WebP crops and
scene-thumbnail removal, contexts are the largest component on all four clips.
Scene thumbnails were removed because they duplicate a nearby context, not
because scene embeddings are free: the 300-capsule z210 still spends 5.21 MB on
context evidence. A production system should add an explicit evidence budget,
adaptive context placement around interactions, and possibly a context codec
or a small learned compressor. Context WebP is not a drop-in win because small
objects are sensitive to its smoothing.

## 7. Threats to Validity

- Pseudo-GT is produced by the same detector family used at query time; it
  under-detects fine objects and can reward detector-specific behaviour.
- The hand-written QA sets are small (8-10 questions) and were developed
  alongside the system. The automatic questions reduce but do not eliminate
  this risk.
- All experiments use one GPU (RTX 4060 Laptop, 8 GB) and one model stack
  (YOLO-World, OpenCLIP ViT-B/32, MediaPipe). Latency and memory will differ
  elsewhere.
- The synthetic world validates retention mechanics but uses vector drawings
  that CLIP cannot recognise; it is not evidence of semantic ability.
- Same-label instance ambiguity is not solved in general; the any-instance
  metric exposes the gap.
- Four of the 22 short-clip answers depend on CLIP fallback rather than a
  query-time detector. Detector-only semantic scores are .50 Cook, .75 Switch,
  and .75 Play (Section 5.13); the hybrid scores should not be read as pure
  detector accuracy.
- The semantic matcher is a lenient substring test. In the held-out eating QA
  it accepts “desk (work table)” for the expected “table,” so the reported
  .667 is higher than the human-judged 3/6. Report both when support
  attribution matters.
- Detector-scale transfer is unverified and currently fails. On the same
  compact Cook store, YOLO-World-L scores semantic .20 (loc@.30 1.0, IoU .645,
  7.2 calls) versus .70 for S; object labels transfer, but support phrases
  become shelf/desk/box. Support remeasurement and the surface head did not
  recover them. The headline is therefore detector-specific and pseudo-GT,
  not evidence of cross-detector robustness.
- Held-out human QA is six questions from one clip. It shows transfer of
  object memory to a new room, but the TV/window failures are support-ontology
  and CLIP-fallback failures, not evidence that the answers are generally
  grounded.
- The optional surface head is validated on three small held-out QA sets. It
  improves wall/floor relations but can override a media-console TV at a frame
  edge, and it does not ground a game box on a low-table-fraction crop; it is
  not a general support-relation model.
- Absence is unverified.  On the unseen `eat_1` calibration, "not found by the
  detector in all retained contexts" was wrong for 4/15 present terms, and
  "found" was wrong for 4/11 absent terms; scanning 4 to 48 contexts did not
  move either error materially.  The hybrid path answers 7--8 of 11--12 absent
  terms.  These rates are from one clip and one detector, and one human absent
  label was corrected after the run; they bound the claim, not the world.
- Support attribution can be degenerate, not just noisy.  On `eat_1` eight of
  nine supported detector answers say `shelf` (including `person` and
  `refrigerator`), because background cabinets overlap the subject in 2-D.
  State-at-time answers inherit this failure and a "held" state does not exist
  in the answer path.
- The fixed-label COCO comparison is post hoc, uses different operating points,
  and covers 20 of 26 probes; it is a diagnostic pointing at class competition,
  not a second calibrated benchmark.
- The opt-in state path is one protocol-defined clip (19 questions), one
  post-hoc transfer clip (9 questions) and five pre-registered replications
  (14, 12, 13, 13 and 13 questions), annotated with vision-assistant assistance
  rather than independent human labelling.  The first pre-registered
  replication answers all five absent probes correctly but misses all seven
  positives, because the living room's floor is never a detected support.  The
  second, with the surface head enabled, is 5/12 with **1/5 false presence** and
  a false move.  The third, with the surface head and a fixed-label veto, is
  7/13 with 0/5 false presence but downgrades a true chair because COCO misses
  it; without the veto the same clip is 8/13 with 0/5, so the veto did not
  replicate the `play_0` gain.  The fourth, testing the soft-object floor rule
  on an area rug, is 8/13 with **1/5 false presence**; the rug's floor fraction
  stays below the override, so the rule never fires, and a post-hoc veto
  removes the cup (9/13, 0/5).  The fifth, a second living room with a different
  rug, is 11/13 with 0/5 (10/13 strict), so the rule is scene-dependent rather
  than universal.  The 0/5 false-presence results are therefore clip-specific
  and paid for in recall, not a safety guarantee.  The competing bank is a
  household/office prior, the context scan covers 32 of 47 frames, and the
  support-under rule uses 2-D geometry, not depth or hand contact, so a "held"
  state is still not represented.  A naive landmark-in-object-box held check
  over-calls on the plate (61/80 detections) and misses the knife (0/6),
  confirming that grasp needs keypoint geometry or depth, not another
  containment rule.
- No human study, no comparison to a full VLM baseline, and no multi-seed
  variance are reported yet.

## 8. Reproducibility

```bash
# Ingest + hand-written QA, dumping a compact split store
python scripts/spore_real_bench.py \
  --clip data/real/aria_cook_45s.mp4 \
  --qa data/qa/cook_45s.json \
  --dump research/spore/results/cook_store/store.json --dump-split \
  --out research/spore/results/cook.json

# Held-out automatic questions
python scripts/spore_autoeval.py \
  --clip data/real/aria_play_45s.mp4 \
  --store research/spore/results/play_store/store.json \
  --out research/spore/results/autoeval_play.json \
  --max-questions 10

# Compact index + evidence
python - <<'PY'
from chronicle.perception.capsules import CapsuleStore
store = CapsuleStore.load("research/spore/results/gap_cook/store.json")
store.save(
    "research/spore/results/gap_cook/index.json",
    split=True,
    include_view_images=False,
    include_scene_images=False,
)
PY

# Detector-free scene-recall probe
python scripts/spore_scene_eval.py \
  --clip data/real/aria_walk_60s.mp4 \
  --out research/spore/results/aria_scene_recall.json
```

Models: `yolov8l-worldv2.pt` / `yolov8s-worldv2.pt`, OpenCLIP
`ViT-B-32`/`laion2b_s34b_b79k`, MediaPipe hand landmarker. Hardware: RTX 4060
Laptop 8 GB, CUDA, PyTorch, Python 3.12.

## 9. Conclusion

SPORE is a working sparse perception layer for Chronicle: it stores
interaction-centric evidence without committing to a vocabulary, binds names
only when asked, and keeps a compact index that an LLM can read while evidence
stays in cheap sidecar blobs. The current limits are clear and measurable:
fine objects are detector-bound, same-label instances remain ambiguous,
long-video evidence storage still needs an explicit budget, absence is not
verifiable, and grounded state answers are support-bound -- a pre-registered
living-room replication detected four of the five positive objects but could
not ground the room's floor, so positive state recall does not yet transfer
beyond tabletop scenes.

## Appendix A: Default configuration

`sample_fps=4.0`, `max_width=640`, `change_threshold=.035`,
`keyframe_max_gap=1.2`, `max_views=5`, `max_capsules=300`,
`context_quality=82`, `context_min_gap=.75`, `context_max_gap=1.5`,
`context_fusion=True`, `context_fusion_box="adaptive"`,
`context_fusion_spread=.4`, `context_sweep_frames=5`, `query_capsules=8`,
`query_views=2`, `count_contexts=32`, `count_track_gap=20`,
`count_peak_confidence=.45`, `clip_margin_center=.16`,
`support_remeasure=False` (opt-in support-only repair),
`support_crop_margin=.75` (local crop for support re-measurement),
`scene_recall=False`, `scene_recall_top_k=3`, `scene_recall_min_score=.15`,
`scene_prompt_templates` = six generic variants (opt-in; absolute scores are
not calibrated for absence),
`state_queries=False` (opt-in grounded presence/still/moved answers),
`state_contexts=32`, `state_time_window=2.5`, `state_still_window=1.5`,
`state_min_confidence=.30`, `state_min_observations=2`,
`state_verify_labels=()` (the eval harness supplies the generic 43-label bank;
the engine default leaves verification off), `state_verify_margin=.05`,
`state_surface_support=False` (opt-in ADE20K surface fallback for state),
`state_fixed_verify=False` (opt-in COCO veto for positive presence answers),
`state_fixed_model="yolov8s.pt"`, `state_fixed_threshold=.50`,
`state_fixed_floor=.05`.

## Appendix B: What not to claim

- Do not claim 60/60 or 7/40 as general video understanding.
- Do not claim human-level object naming.
- Do not claim fine-object recall from the current detector.
- Do not claim the pseudo-GT is exhaustive.
- Do not claim verified absence. A `not_observed` verdict means the query
  detector found no supported instance in the scanned contexts; it is not a
  fact about the world.
- Do not claim general state tracking. The opt-in path is one clip, 19
  questions, and lacks a "held" state.
