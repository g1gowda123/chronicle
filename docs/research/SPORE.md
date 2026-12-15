# SPORE: Sparse Perception with Open-vocabulary Retrieval and Evidence

> **Historical Iteration Log (Nov 2026).** For current frozen results (`spore-eval-v3`), Ego4D benchmarks, and canonical framing, read [SPORE_PAPER_SUBMISSION.md](SPORE_PAPER_SUBMISSION.md) and [EGO4D_EVAL.md](EGO4D_EVAL.md).

Status: research design, branch `research/spore-perception`.

Implementation status: **working prototype on `research/spore-perception`.** The
current handoff, branch map, experiment results and next steps are in
[`HANDOFF.md`](HANDOFF.md). Read that first.

The prototype lives in `chronicle/perception/capsules.py` and
`chronicle/perception/spore.py`; benchmarks are in `scripts/spore_*.py`.


## Thesis

Egocentric perception should not be a dense, vocabulary-specific feed-forward pass.
It should be **late-binding**: store label-free, interaction-centric visual evidence
while the video is ingested, and bind semantics only when a query needs them.

> Perceive less. Name later.

This is a perception-layer change, not a new memory architecture. Chronicle keeps
its existing graph, timeline, query engine, provenance, and local-first runtime.

### Host boundary

SPORE is intentionally a perception engine, not a second memory system. The core
(`capsules.py`, `spore.py`) does not import `chronicle.graph`,
`chronicle.semantic`, or `chronicle.integration`; it uses only shared primitive
types. `SporeAnswer.citations` exposes portable evidence rows (time, capsule id,
label, bbox, support, confidence, provenance), and a host adapter maps those to
its own answer/graph citations. Chronicle remains canonical for entities and
state; the SPORE store is an evidence cache, not a parallel graph. This keeps
the engine benchmarkable standalone while giving the product one query, UI, and
provenance path.

## Why the current layer fails

- Dense detectors spend compute on frames with no relevant evidence.
- Fixed vocabularies miss the objects a user actually asks about.
- Small objects are lost because every frame is processed at the same scale.
- Captions are treated as facts even when they are not grounded.
- A single clip becomes the benchmark, which hides the general failure.

## Architecture

### 1. Cheap causal encoder (ingest)

- Low-resolution frames at a low rate.
- Hand/object motion and visual-change gating.
- Contact proposals: hand near object, object motion, support change.
- OCR triggers on text-like regions.
- Audio VAD + ASR segments.
- No dense object vocabulary is required.

### 2. Capsule store

- `ObjectCapsule`: track id, time range, best views, CLIP embedding, hand/contact
  state, support relation, optional bound label.
- `ActionCapsule`: contact window, hand motion, before/after object state.
- `SceneCapsule`: keyframe and global embedding.
- `TextCapsule`: OCR token, region, time.
- `SpeechCapsule`: transcript segment, time, speaker role if known.

Capsules are pre-semantic by default. A label is an attachment, not an
ingestion requirement.

### 3. Query router

- Parse the question into intent, object/action terms, time, and relations.
- Retrieve candidate capsules using time, CLIP similarity, transcript overlap,
  and existing graph state.
- Allocate a fixed budget: e.g. at most K object capsules, M action windows,
  one scene capsule, two speech segments.

### 4. Foveal late binding

- For each candidate object capsule, run a small open-vocabulary detector or
  segmenter only on its best view, using query/transcript nouns as prompts.
- For action capsules, run a small action model or VLM only on the contact
  window's best 4-8 frames.
- Verify with visual similarity and temporal consistency.
- Bind a label only when evidence passes the confidence/provenance check.

### 5. Evidence fusion and abstention

- Write only grounded facts into the Chronicle graph.
- Preserve source, time, region, model, confidence, and capsule id.
- If no capsule supports the query, return `unobserved` instead of a caption.

## What is novel

The novelty is **deferred semantic binding**, not MoE or foveation alone.

- Most open-vocabulary systems decide the vocabulary at ingestion and run a
  detector densely.
- Most efficient video systems route tokens or keyframes inside a VLM.
- SPORE stores label-free object/action capsules and binds them at query time
  against a persistent memory.
- The router chooses **which evidence to acquire**, not just which tokens to keep.
- The same capsules support later queries for objects that were never named
  during ingestion.
- An opt-in inventory path answers "what is on the table?" by sampling support
  contexts across the clip (12, expanding to 24 or 48 when the first batch
  finds nothing), detecting a candidate vocabulary, and keeping objects whose
  centres lie on the support box. A generic 43-label household/office bank is
  usable with confidence-gated persistence (low-confidence detections need two
  contexts) plus alias and duplicate-box suppression. On Switch it yields
  "joy-con on the work table" instead of "joy-con, remote, phone"; caller-label
  inventory remains 8/8. It is a grounded listing operator, not a general
  captioner; the main results table keeps the base Switch score and reports
  the inventory variant separately.
- Support surfaces are also queryable targets: when a support term routes no
  object capsule, the engine runs context fusion and accepts an unattributed
  support track, with aliases mapping table/work table/desk/countertop. On
  Play, a fresh engine now answers "table at 2.0s" instead of abstaining, at
  4.75 vs 5.0 mean calls and unchanged semantic/loc/IoU; there is no dense
  table target, so this is routing robustness, not a localisation gain.
- Support selection can be re-measured on demand (`--support-remeasure`). The
  target and support prompts compete for detector capacity, so a shelf can
  suppress the countertop under a plate. When the selected support box has
  IoU < .02 and its centre is more than 1.5× the object's reach away, the engine
  runs a support-only detector pass on a crop around the object
  (`support_crop_margin=.75`; zero falls back to the full frame), then
  overrides only when that pass returns a label. On compact Cook with S the
  plate changes from `shelf` to `countertop`; semantic stays .70 because the QA
  expects `bowl`, and calls rise 7.9 → 8.1. With L the crop also corrects the
  plate, but QA stays .20 and the knife is still `shelf`; the QA labels are
  noisy (the “cup” at 19.6 s is a mug on the shelf, the plate at 44.2 s is on
  the countertop). Switch (inventory) and Play are unchanged. This is opt-in
  and validated on one clip; it repairs the support phrase, not the
  destination.
- The query parser handles common natural-language variants before term
  extraction: contractions, "can you tell me where ...", "located" suffixes,
  "what is the colour/color of ...", "when was ... first touched", and "where
  did ... end up". Eight parser tests cover these forms; paraphrases return
  the same bindings as canonical questions, and all saved-store benchmark
  scores are unchanged. This is an interface robustness measure, not a
  perception gain.
- A trailing spatial qualifier ("on/at/in the table", "on the shelf") is
  extracted for non-count questions and filters bindings by the detector's
  support aliases (table/work table/desk/countertop). Unknown surfaces such as
  "on the left" are ignored rather than guessed. Unit tests cover extraction,
  alias matching, and rejection of a cup on the wrong surface; on the saved
  `debug_cook` store, "plate on the table" returns `countertop` and "plate on
  the shelf" abstains. This is a query constraint on an existing support label,
  not a new perception signal.
- Explicit spatial relations ("next to", "near", "beside", "left/right of",
  "above/below") are parsed into a target and anchor. The anchor is bound
  separately, then target bindings are filtered by frame-relative box geometry
  (edge gap relative to object size, with a side check for directional
  relations). This is a heuristic query-time constraint, not calibrated 3-D
  reasoning; it is tested with synthetic boxes and a saved-store smoke test,
  but has no benchmark claim. "What is next to the cup?" is not yet handled.
- Support-qualified counting uses the same grounded inventory path with the
  caller's count term as its candidate label: "how many plates are on the
  table?" runs a strict support-only anchor match, clusters detections per
  frame, and returns the largest simultaneous instance count rather than a
  temporal union. On the compact Cook store it answers "2 plates on the
  table" in 16 detector calls; the same question about the shelf abstains
  after 31 calls. The count is evidence-backed and does not claim absence:
  a zero means the inventory found no supported instance, not proof that none
  existed. It is opt-in through the question, with no change to the default
  QA path.
- A detector-free scene-recall path ranks explicit "when did I see X?" /
  "when was X visible?" questions by cosine-scoring text against retained
  `SceneCapsule` embeddings. The default text side averages six generic
  prompts; on a 60 s outdoor walk this retrieved 5/6 informative landmarks at
  top-1 (stairs, person, building, cup, painted curb sign) and 8/8 at top-3
  with zero detector calls and no extra image storage. A glass door is still
  top-1 false (top-3 at 8.6 s). A twelve-term absent probe scored .189-.275;
  all twelve exceeded the .15 gate and AUC was .823, so absolute CLIP scores
  still cannot verify absence. z-score/margin/centering probes did not help
  (z-score AUC .438), and a 3x3 tile variant cost 9x scene embeddings for no
  top-1 gain. The path is opt-in and only ranks a term assumed present.
- Presence/absence was calibrated on an unseen fifth Aria window (`eat_1`,
  30-75 s) with a 26-term human probe set committed before the first ingest.
  At the .22 query floor, 10/14 human-present terms are found somewhere and
  7/12 human-absent terms stay clean (max-confidence AUC .685). The absent-term
  detections are category substitutions (a glass as `mug` .77 and `bottle`
  .62, a plate of chips as `bowl` .60), not noise. Scanning 4 vs 48 contexts
  moves term-level false negatives only .351->.286 and leaves false positives
  at .33-.42, so the limit is detector grounding, not the sampling budget: 47
  contexts x 26 terms (1,222 calls) takes 13.5 s. The shipped query path is not
  a negative test: detector-only abstains on 5/14 present terms and answers
  4/12 absent terms; the hybrid CLIP fallback answers 8/12 absent terms.
  Support attribution is degenerate on this clip (eight of nine supported
  detector answers say `shelf`, including `person`), because background
  cabinets overlap subjects in 2-D. A post-hoc COCO YOLOv8-S pass over the same
  20 covered terms leaves 10/10 absent terms clean at .50 (YOLO-World 8/10) and
  finds `sandwich`/`table` in 47/47 contexts, but has no class for six probes;
  this points to a two-detector design (fixed-label negatives, open-vocabulary
  exploration), not threshold tuning. Do not claim absence, and do not use
  hybrid answers for state questions. See [`ABSENCE.md`](ABSENCE.md).
- An opt-in state path (`state_queries=True`) answers explicit yes/no and
  state questions with a verdict (`present` / `moved` / `stayed` /
  `not_observed` / `unknown`) instead of forcing every question through
  "where is X?" binding. On a sixth unseen Aria window (`cook_0`, 50-95 s) and
  19 questions written before the first run, it scores **16/19** with
  **0/6 false presences** on absent-object probes; the default binding path
  cannot represent "still"/"moved" at all and its presence answers are not a
  negative test. The competing-label check is the safety mechanism: a
  target-only prompt called a toaster a `kettle` at .51, while a generic
  43-label bank puts `toaster` at .50 and `kettle` at .35, downgrading the
  answer to "ambiguous evidence" (15/19 and 1/6 false presences without the
  check). Support is assigned by `_support_under`, which rejects a support
  above the object's centre unless it contains the object; this fixes a shelf
  above a toaster but cannot recover a frame where the correct surface is not
  detected. The three remaining misses are detector-bound (rice cooker,
  cutting board, still rice cooker). Cost is 27.6 detector calls/query versus
  3.7 for the default path; the path is opt-in and does not change any shipped
  benchmark. See [`STATE.md`](STATE.md). A post-hoc transfer check on the
  eating room (`eat_0`, 9 questions) keeps the safety result (0/4 false
  presences, 9/9 lenient) but only 6/9 strict supports: the wooden dining table
  is labelled `desk` in the clip-level scan, the same support bottleneck as
  `eat_1`. The state path withholds bottle/laptop/hammer/fork on the table;
  the default path answers the bottle question. A pre-registered living-room
  replication (`play_2`, 14 questions, committed before the first ingest) is
  negative on positives: **5/14 overall, 0/5 false presences, 0/7 positives**.
  The room's floor is never detected as a support, the coffee table is usually
  `desk`, the basket is supported by its own label, and the orange box is never
  detected. Positive state recall is therefore tabletop-specific; the safety
  result is conservative silence, not general state tracking. Post hoc, an
  opt-in ADE20K surface head (`state_surface_support=True`) repairs the
  support label without changing detection: `eat_0` becomes 9/9 strict
  (dining table `desk`->`table`), `play_2` rises 5/14->7/14 (sofa/chair get
  `floor`), `cook_0` is unchanged; the box/book/basket misses remain object
  side. The pre-registered `play_0` test with the head enabled is **5/12 with
  1/5 false presence** (a cup on the desk) and a false move (sofa), so the head
  is a diagnostic, not a validated fix. A pre-registered `play_1` test with the
  surface head + fixed-label COCO veto at .50 scores **7/13 with 0/5 false
  presences**, but the same clip without the veto is **8/13 with 0/5**: the
  veto caught no false positive and downgraded a true chair because COCO misses
  it. The `play_0` cup removal did not replicate, so the veto is not a
  validated fix. Box/blanket misses and the false move remain. Excluding the
  queried object's own class from support candidates (`box`/`basket` are also
  support labels) recovers `presence_basket` on `play_2` (7/14->8/14 with the
  surface head) but leaves box/book and all other clips unchanged. A
  pre-registered `play_3` test of the soft-object floor rule on a large area rug
  is negative: 8/13 with **1/5 false presence**, because the rug's floor
  fraction stays below the override and the rule never fires; a post-hoc veto
  removes the cup (9/13, 0/5), but the `play_1` pre-registration remains
  negative, so the veto benefit is clip-dependent. A pre-registered `clean_0`
  replication of the same soft-floor rule is positive: **11/13, 0/5** (10/13
  strict), with the rug, sofa and armchair on `floor`, so the rule is
  scene-dependent rather than universal. See [`STATE.md`](STATE.md).

Closest work: SmartRes (dynamic resolution routing), Q-Gate (query-modulated
keyframe selection), EgoP2C (plan-perceive-compose), WISH/EgoLoc (hand-object
evidence). None of these defer object semantics into a persistent capsule store
for a memory/query system.

## DeepSeek-style efficiency mapping

- Sparse activation -> only selected capsules/experts run.
- Compressed state -> capsules and best views, not dense frame features.
- Cross-frame reuse -> object tokens persist across frames; update on change.
- Heterogeneous experts -> object, action, OCR, speech, scene.
- Budgeted inference -> a hard compute budget per query.
- Causal encoder/decoder -> cheap online encoder; expensive query-time decoder.

## Evaluation

Domains (at least two, held-out scenes):

- cooking (Cook clip),
- assembly/manipulation (HoloAssist),
- eating, cleaning, social, and outdoor windows from the Aria Gen 2 Pilot
  release (see [`DOMAINS.md`](DOMAINS.md)),
- scene/text-heavy egocentric clip.

Metrics:

- evidence recall/precision for objects and actions,
- QA accuracy,
- open-vocabulary binding accuracy on classes absent from the ingest vocabulary,
- expert calls per query, frames processed, peak VRAM, latency,
- abstention calibration.

Baselines/ablations:

- current dense YOLO-World + Florence pipeline,
- uniform frame sampling + VLM,
- resolution routing only,
- SPORE without hand/event gating,
- SPORE without best-view selection,
- SPORE without late binding.

## Current results (short clips, pseudo-GT from dense YOLO-World)

Four real egocentric clips are used as *development* evidence, not as general
video-understanding claims. Dense YOLO-World at 4 fps is pseudo-ground-truth.

| clip | compact store | loc@.30 | loc@.50 | mean IoU | semantic | detector calls/query | dense calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cook 45 s | 3.11 MB | 1.00 | 1.00 | .826 | .70 | 7.9 | 150 |
| Switch 34 s | 1.95 MB | .75 | .75 | .611 | .875 | 7.4 | 128 |
| Play 45 s | 3.11 MB (300-cap) | .667 | .667 | .475 | 1.00 | 5.0 | 150 |
| HoloAssist z210 257 s | 7.55 MB (300-cap) | 1.00 | 1.00 | .77 | .05 | 12.7 | 962 |

Compact stores are split index plus evidence blobs with capsule view pixels
and scene thumbnails omitted; context frames remain. Full split stores with
both pixel sets are 5.00/3.75/5.98/13.35 MB; monolithic stores are
6.46/4.69/7.74/17.07 MB.

### Held-out Aria domains (automatic pseudo-GT)

Four windows selected before any SPORE run: eating, cleaning, social, and
outdoor. Each is 45 s at 4 fps; questions are generated from dense YOLO-World
tracks, 12 per clip, budget 8.

| domain | clip | semantic | loc@.30 | mean IoU | calls/query | dense calls |
|---|---|---:|---:|---:|---:|---:|
| eating | `aria_eat_0_45s` | 1.000 | .917 | .711 | 3.33 | 150 |
| cleaning | `aria_clean_0_45s` | 1.000 | .833 | .678 | 4.50 | 150 |
| social | `aria_play_3_45s` | 1.000 | .917 | .719 | 4.75 | 150 |
| outdoor | `aria_walk_0_45s` | 1.000 | .833 | .617 | 5.25 | 150 |
| **all** | | **1.000** | **.875** | **.681** | **4.46** | **150/clip** |

This is a retention/routing result, not independent open-world accuracy:
the same dense detector supplies the questions and reference boxes. Support
relations remain noisy (`sofa on the basket`). One general parser fix came out
of the outdoor clip: bare “Where is the person?” is now a valid people query
instead of being dropped as a stopword.

On the same hand-written QA used by the research branch, SPORE scores Cook
7/10, Switch 7/8, and Play 4/4; the corresponding `main` numbers were Cook
8/10 and Switch 7/8. SPORE therefore does **not** beat `main` on accuracy in
this comparison. Its measured advantage is efficiency: ~5–8 detector calls per
query versus 128–150 dense calls, with 1.95–3.11 MB compact stores. A post-hoc
frame audit found two Cook silver-label errors (the cup is on the shelf, the
plate is on the countertop); correcting only those labels gives a diagnostic
9/10 (.90), while the remaining “slicing” miss is a genuine action-grounding
gap. The audit is not independent and the original .70 stays the comparable
headline; see `docs/research/QA_AUDIT.md`. Do not tune on Cook. See
`docs/research/DOMAINS.md` for the comparison table.

**Held-out human QA (eating).** A six-question set was annotated from visual
inspection of `aria_eat_0_45s` and committed (`ec501bb`) before the first run,
so it is independent of the automatic dense-question generator. The clip has
three people at a dining table, plates, pink/orange cups, a wall-mounted TV,
and a window. Results: lenient semantic **4/6 (.667)**, human-judged **3/6
(.50)**, loc@.30/.50 **.80**, mean IoU **.64**, **4.5 calls/query** (27 total
vs 150 dense), 30.6 s ingest, 5.24 MB in-memory store, 1.34 GB peak VRAM.

| question | answer | expected | IoU | outcome |
|---|---|---|---:|---|
| table | `table at 20.0s` | table | .807 | pass |
| cup | `cup on the table (countertop) at 19.2s` | table | .772 | pass |
| plate | `plate on the desk (work table) at 20.0s` | table | .238 | wrong support; substring match only |
| cup colour | `cup is red at 19.2s` | red/orange | .772 | pass |
| TV | `tv on the desk (work table) at 20.0s` | wall | .609 | object detected, support wrong |
| window | `window on the table (countertop) at 19.6s` | wall | .000 | CLIP fallback, no dense target |

The semantic matcher counts “table” inside “work table,” which is why the
plate row looks like a semantic pass despite the wrong support. Object memory
transfers to this room (TV IoU .609); the **support ontology** does not
(table/desk/shelf/floor, no `wall`), and the window CLIP fallback is
ungrounded. Do not tune the QA on this clip; a wall-support hypothesis must be
tested on a separate clip.

**Wall-support probe (negative).** Six questions were committed for the
held-out living-room clip `aria_clean_0_45s` (`c85be76`) before the change.
Baseline semantic was **0/6** (TV→shelf, sofa/chair→desk, window abstained).
Adding `wall` to `_SUPPORT_LABELS` gave only **2/6** (sofa/chair→floor); the TV
still used the shelf and the window still abstained. Cook then regressed
**.70→.60**, IoU **.826→.792**, and cup counting **2→1**. Reverted. The
missing label is not the whole bug; support selection needs place geometry or
a learned support model, and any retry must be validated on separate QA.

**Semantic-segmentation support head (opt-in).** The wall-label experiment
showed that support *selection*, not just the label vocabulary, is the
bottleneck. A 3.75 M-parameter ADE20K SegFormer-B0 now supplies dense
wall/floor/table/shelf masks behind an opt-in `--surface-support` flag. The
override is conservative: wall-mounted objects may move to `wall`, furniture
on a desk/shelf may move to `floor`, and tabletop objects on a desk/shelf may
move to `table`; a specific horizontal support is never replaced by another
horizontal support. Held-out eating QA rises from 4/6 lenient (3/6 human) to
**6/6** (plate and window fixed), and held-out clean rises from **0/6** to
**3/6** (TV, sofa, chair); Cook, Switch, and the original Play clip are
unchanged. On a new held-out `play_3` social clip the head goes from 2/6
lenient (1/6 human) to **4/6 lenient (3/6 human)**: sofa/chair→floor and
window→wall are fixed, but a media-console TV at the frame edge is wrongly
changed from shelf to wall, and the game box remains on a desk. Cost is about
0.2–0.5 s per query and +0.18 GB peak VRAM, so the feature is off by default
and is not part of the headline table.

**Detector-only ablation.** The hybrid default can rescue an object from a
CLIP-scored capsule view when the query detector does not fire. Re-running the
three short clips with `--mode detector` gives semantic .50 Cook, .75 Switch,
and .75 Play, versus .70/.875/1.00 hybrid. The four recovered answers are the
Cook rice cooker and cutting board, the Switch console, and the Play shoe.
Localisation is essentially unchanged (Cook IoU .825, Switch .611, Play .443),
so the fallback mainly adds recall. The four answers are correct on these
clips, but this is a small sample; report detector-only as the conservative
grounding baseline rather than treating hybrid scores as pure detector
accuracy.

**Synonym probe (opt-in).** `synonym_binding` bridges a query noun to labels
the detector actually emits (for example rice cooker → instant pot), but only
after the alias appears in at least two retained contexts and the crop passes a
CLIP similarity check (.22). The current probe samples up to 32 contexts across
the whole store, including both endpoints, because the Cook cutting board is
visible at 0 s and 35.6 s while the query is at 12 s. It detects with the term
and its aliases at a **.22 detector floor** (the global floor is .30); support
labels are applied in a second pass on the winning frame, because adding them
to the synonym prompt suppresses the alias.

On Cook detector-only this lifts semantic from .50 to **.70**, grounding both
the rice cooker (confidence .49) and the cutting board (.28) with countertop
support, at 14.3 detector calls/query. The hybrid run is unchanged at .70 with
7.9 calls, clean and Play3 detector-only are unchanged (0/6 and .333), and
Switch is unchanged at .75. No cutting-board or rice-cooker alias hits appeared
in 36 sampled clean/play/walk contexts. The gain is a detector-only diagnostic,
not the headline default.

The probe also shows that YOLO-World is not compositional. On 32 sampled Cook
contexts, cutting-board hits were: term alone 0, term+aliases 1,
term+aliases+support labels 0, term+aliases+five calibration labels 2, and
term+aliases+five random labels 2. Five independent 3-label banks
(`laptop/book/shoe`, `bottle/plant/chair`, `car/tree/building`,
`phone/keys/bag`, `remote/monitor/cable`) each produced 2 hits at .30–.44;
`object/item/thing` also produced 2, while colour words produced 4 and shape
words 1. Rice cooker was more stable: aliases alone 17 hits, support labels 16,
calibration labels 14. The effect is therefore **prompt-set calibration**, not
semantic tabletop anchoring; support labels are the specific failure. A
threshold sweep then showed the bank was only a proxy for a lower detection
floor: alias-only hits rise from 5/32 at .30 to 14/32 at .20, and the
end-to-end alias-only .22 run matches .70 (while .25 falls to .60). The bank
has therefore been removed from the shipped path; the floor is the mechanism.
The floor and endpoint sampling were chosen after inspecting Cook, so this is
still a post-hoc probe; query-time vocabulary expansion is a diagnostic, not a
general safe recall mechanism.

The score shift is **architectural, not a post-processing artefact**. The
YOLO-World-v2 `WorldModel` contains four text-conditioned `C2fAttn` layers, so
changing the prompt set changes the image features as well as the class
weights. On the same Cook frame, the target text embedding is unchanged, yet
the target score rises from .146 (term alone) to .343 (term plus the
calibration bank); rebuilding the predictor gives the same scores, and
`agnostic_nms` does not change them. The prompt set is therefore part of the
model's visual computation, which is why no score normalisation removes the
effect; the .22 floor is a pragmatic workaround, not a mechanism fix.

**Detector capacity.** A query-time YOLO-World-L swap without rebuilding
memory is negative on short clips: Cook semantic .70→.20, Switch .875→.625,
and Play loc@.3 .667→.333, with 2.17 GB peak VRAM. The larger model adds
cutting-board and tomato recall, but its boxes and support choices are not
interchangeable with the small-model memory. A larger detector is not a free
upgrade; it needs co-designed ingest, routing, and evaluation.

**Held-out outdoor transfer.** A five-question human set on
`aria_walk_0_45s` (person, shirt colour, first appearance, people count, car)
was committed as `2b61849` before the run. The default engine scores **0/5**:
the dense detector has no person target, the query detector misses the person
at 24.0 s, the car is detected at 8.0 s but has no outdoor support label, and
the parser treats `person's shirt` and `first see` as object terms. An opt-in
`--context-fallback` path binds unrouted objects directly from keyframes. A
post-hoc rerun combining fallback, a road/sidewalk surface rule, and two
parser fixes reaches **2/5 semantic**: `person on the road at 24.0s` and
`car on the road at 8.0s` (loc@.30/.50 .75/.75, IoU .614, 8.4 calls/query).
Shirt colour is still blue instead of green/teal, first appearance is 0.8 s
instead of 24.0 s, and count is 2 instead of 3. Because the parser and outdoor
rule were written after inspecting this QA set, the 2/5 is a post-hoc
diagnostic, not a clean held-out estimate. A second 60 s outdoor clip
(`aria_walk_60s`, QA `4af714c`) did not replicate it: baseline and
fallback+surface both score **0/5**. The person is detected at 54.2 s but the
stairs do not satisfy the road rule; cup and sign are not detected; first
appearance is 0.0 s and count is 2. Outdoor support is therefore a post-hoc
diagnostic, not a general capability. Fallback and surface support stay
opt-in and out of the headline table.

- Ablation call counts below predate disabling the redundant crop fallback;
  absolute calls are higher there, while accuracy/storage trends are unchanged.
  Cook IoU values of .692 in older ablations predate adaptive fusion; the
  current default is .826, and the direction of each effect is unchanged.
  The gain is phase-conditional: at 4.4 fps adaptive/mean is .826/.692, but at
  3.6 fps both are .371 because that ingest loses the cup evidence; absolute
  scores are ingest-phase sensitive.
- The z210 aggregate is 2/40 and is dominated by task mix. One object-identity
  and one counting answer are correct; object location is 0/6 because the
  questions ask for place labels such as “Work Table”, not object boxes, while
  error correction needs instructor speech and temporal/activity questions
  need verbs. Only identity and counting are in the current object-memory
  scope (2/14). z210 has no audio stream.
- Evidence per answer (unique bytes on the provenance chain): 66.3 KB Cook,
  34.6 KB Switch, 65.2 KB Play, 35.9 KB z210 — 2.1% / 1.8% / 2.1% / 0.5% of
  the compact store. Detector calls, not evidence fetches, dominate query cost.
- Context-free crop binding is much weaker: Cook loc@.30 .25 / IoU .246,
  Switch loc@.30 0 / IoU .108. Retained full keyframes, not better crops, are
  the main source of the gain.
- JPEG quality matters: at q72 the thin held knife disappears; q82 restores it.
- Cross-frame track fusion fixes instance ambiguity (two joy-cons): Switch
  loc@.30 rose .25 → .75 after associating detections across five contexts and
  scoring tracks by a temporally weighted geometric mean of confidence.
- Adaptive fusion box: tracks whose five context boxes agree (mean pairwise IoU
  ≥ .4) keep the smoother weighted mean box; spatially inconsistent tracks use
  the detection nearest the question time. Cook mean IoU rises .692 → **.826**
  and loc@.50 .75 → **1.00** with semantic unchanged (.70); Switch and Play are
  unchanged. Unconditional representative fusion is unsafe (Switch .611 →
  .533, Play .475 → .217). Defaults: `context_fusion_box="adaptive"`,
  `context_fusion_spread=.4`.
- Action-indexed temporal retrieval answers "when did … first" by forward-
  scanning sparse contexts: Switch first joy-con pick-up at 3.7 s (annotated
  4.2 s); Cook first cup touch at **4.6 s** (annotated 4.5 s). The first-touch
  scan requires a detection to contain a MediaPipe fingertip, so a large hand
  box overlapping a cup on a shelf no longer counts as contact. The same
  fingertip rule in action segmentation reduced recall and was rejected;
  actions still use hand-box/palm contact.
- `ObjectCapsule.trajectory` derives a frame-normalised path from the retained
  views, so an LLM can read direction/displacement without decoding pixels.
  On the synthetic world (seed 7) it classified 7/8 matched objects as moved;
  an untouched coin was a false positive from camera parallax, and requiring
  contact dropped it to 5/8. Translational camera compensation made the result
  worse (4–6/8), so it was reverted. Keep the field as diagnostic metadata
  only: it describes apparent motion, not world motion or absence.
- Capsule crops are attention records, not detector inputs. With keyframes
  retained, the crop detector fallback changed zero answer strings on
  Cook/Switch/Play and only two wrong timestamps on z210. Disabling it by
  default cuts calls 13.7 -> 7.9 (Cook), 12.9 -> 7.4 (Switch), 11.5 -> 5.0
  (Play), 22.5 -> 12.7 (z210), with identical accuracy/localization/IoU. It
  remains available for context-less stores or via `view_binding=True`.
- Steady-state query latency on Cook is now ~201 ms mean / 151 ms median (7.9
  detector calls), down from 617 / 337 ms at 14.4 calls with the redundant
  crop fallback; excluding one-time model/predictor warmup (~8-12 s).
  Vocabulary switching was reduced from ~2.1 s to ~0.11-0.14 s by caching CLIP
  text embeddings per label and updating the live predictor in place.
- Ingest proposal bookkeeping is vectorized: novelty lookup uses one
  candidate-by-capsule cosine matrix (220x faster in a 96x200 microbenchmark),
  and NMS is vectorized (3x). Unit tests assert equivalence with the previous
  greedy/cosine implementations.
- Repeated queries about one timestamp reuse detector output through a bounded
  keyframe/prompt cache. On the Switch store it removed 13 of 110 detector
  calls (12%) and cut warm query time 3.97 s -> 3.33 s (16%), with semantics
  unchanged.
- Session-level prefetch (`--batch-prefetch`) runs one union-vocabulary pass
  over retained contexts before a known question batch. On z210 40 Q, with
  crop fallback off, it cut calls 506 -> 264 (-48%) and query time 11.47 s ->
  5.37 s (-53%), plus 3.28 s prefetch; session 11.47 -> 8.65 s (-25%),
  semantics .05, IoU .768 vs .77. It only pays when contexts are fewer than
  per-question calls (264 vs 12.7/Q here; Cook would not benefit). Prefetching
  all 989 capsule views as well costs 24.79 s and makes the session 33.4 s vs
  8.7 s despite zero query calls; blind view prefetch needs query-aware
  selection.
- Negative result: adaptive context density (0.25 s while a hand action is
  open, 1.5 s idle) increased store size and *hurt* Switch localisation
  (loc@.30 0, IoU .087), because changed context placement altered track
  association. It remains an opt-in ablation, not the default.
- Hand-only context storage saves nothing: hands are present in ~all keyframes.
- Raising the CLIP-only margin threshold to .22 correctly abstains on
  undetectable objects (rice cooker, cutting board, switch console) but also
  suppresses counting candidates. CLIP-only labels need corroboration-aware
  calibration, not a single global threshold.
- Counting uses three signals: simultaneous detections (peak occupancy),
  persistent detector tracks across action-start contexts, and spatial
  clustering of track mean boxes. Peak counting fixes the two joy-con case
  (`2 joy-con controllers`); clustering the six fragmented cup tracks into two
  places fixes the Cook cup count. Detection-to-capsule attribution now weights
  coverage by crop tightness, so count provenance points at the cup capsule
  rather than one background capsule.
- Attribute questions use retained pixels, not another model: the central 70%
  of the bound box is converted to HSV, low-saturation pixels are discarded,
  and coarse hue bins vote. Switch `What colour is the joy-con?` answers `cyan`
  from the blue joy-con; this raises semantic accuracy from .75 to .875.
- Third-domain evidence: on `aria_play_45s.mp4` (no QA, dense pseudo-GT), SPORE
  retains 2/3 dense-detectable objects (book, chair) with loc@.30 .667 and mean
  IoU .475. The moving play scene creates 407 capsules; the 300-capsule budget
  keeps the store compact with identical metrics, so contexts absorb the
  loss rather than object evidence.
- Latency on z210 (7,695 decoded frames) is 298 s ingest at 4 fps sampling; the
  first attempt stalled because compaction was O(n^2) and ran on every frame
  once the capsule cap was exceeded. Compaction is now throttled and tests the
  cheap spatial gate before the appearance similarity; `CapsuleStore.match` is
  vectorised over prototypes.
- Memory is bounded by interaction evidence, not appearance alone. Play-domain
  analysis found only one near-duplicate prototype pair at cosine >= .95 among
  406 capsules, so merging cannot control growth. `CapsuleStore.evict_to`
  ranks capsules by contact window, hand overlap, motion, view quality, then
  recency. On z210 this cuts 1,947 capsules to 300; the monolithic JSON store
  falls 44.2 -> 17.1 MB and the compact split store is 7.55 MB, with
  localisation unchanged (semantic remains detector-limited); Cook, Switch and
  Play keep their headline metrics. Context frames, not capsules, carry most
  answer evidence.
- Counting is stable across serialization: action-start sampling now uses
  temporal bins instead of `starts[::stride]`, which changed every sampled
  context when a 4-decimal timestamp shifted. On fresh and reloaded Cook
  stores the cup count is 2 and semantic accuracy is .60.
- Action capsules are a usable temporal index even without verbs. Against the
  real 12-event HoloAssist switch timeline, a still-fragment pass (same hand,
  no path length, duration <= .8 s, gap <= .25 s) folds tracking fragments into
  their neighbour and leaves longer holds alone. The resulting 24 actions give
  recall 12/12 at temporal IoU .1, 11/12 at .2/.3, 97.2% timeline coverage,
  and precision .917 at IoU .1 / .792 at .2 / .708 at .3 (38 actions before
  the pass: .684/.526/.447). QA is unchanged. Reproduce with
  `scripts/spore_action_eval.py`; verb naming is still open, and thresholds
  were validated on one clip. A duration sweep (.4-5.0 s) spans 26-20 actions
  with a broad 1.2-2.5 s plateau (mean IoU .514, precision@.2 .818, recall@.2
  .917), so .8 s is a conservative default rather than a tuned point.
  Merging across capsule identities by hand-box
  proximity still over-merges (7 actions, recall .58/.25/.17/.17), so identity
  remains the merge gate. A leave-one-out verb probe over the same 12 events
  scored only **3/12** with hand kinematics (duration, displacement, speed,
  path length); adding sparse object displacement from dense detections also
  scored 3/12. A zero-shot CLIP ViT-B/32 probe over matched action midpoints
  and object crops also scored 1/12 in each condition, collapsing onto
  align/grab/place/insert. Verbs need object trajectory/state recorded during
  ingest, not post-hoc hand deltas, CLIP stills, or sparse detector rows.
- Two Cook capability probes remain blocked by the detector: the generic
  46-label bank found no tomato during the slicing interval (10.5-14.5 s), so
  the `tomatoes` activity answer is an ungrounded CLIP fallback; at 44.2 s the
  final plate context has no bowl detection (S finds shelf/plates/toaster/
  knife/countertop), so `plate -> bowl` destination reasoning is not grounded.
  Do not count either as solved.
- Sampling is not monotonically better. On Cook, semantic/loc@.3/IoU are
  .60/.60/.632 at 2 fps, .70/1.00/.826 at 4 fps, and .40/.80/.524 at 8 fps;
  Switch is .75/.75/.649, .875/.75/.611, .75/.75/.573. More frames change the
  temporal phase of retained contexts and can skip a short interaction. Default
  stays 4 fps. Opt-in `rescan=True` re-decodes a 1 s window of the source at
  12 fps only when retained evidence is weak; on the 8 fps Cook store it
  recovers loc@.3 .80->1.00 / IoU .626->.739 at 20.3 calls. On Play it recovers
  the shoe (loc .667->1.00, IoU .475->.717) at 12.75 calls, but adds no
  semantic accuracy at 4 fps Cook/Switch; on a 3.6 fps Cook store it raises IoU
  .371->.587 while semantic stays .40. It is an escalation path, not a default.
- Fine-object limits are detector-bound and source-resolution-bound, not
  prompt-bound: over all 264 z210 contexts, YOLO-World-S returned zero
  detections for game card, SD card, wrist strap, and comfort grip, including
  1.5x and 2.6x hand-zoomed crops (1,372+ calls). A query-time YOLO-World-L
  pass leaves z210 semantic accuracy at .05 (2/40), moves loc/IoU .77 to .83
  on the one dense-detectable object, changes calls 22.45 to 22.2, and uses
  2.2 GB peak VRAM; at 1280 px it still finds none of
  the four fine objects. CLIP top crops for those terms have cosines of only
  .27-.36 and are mostly background. The z210 source is 454x256, so these
  objects occupy only a few pixels; a 2x2 overlapping tile pass with 2x
  upsampling over all 264 contexts yielded only six detections at conf .05,
  all false positives on Joy-Con/console/screen. A direct six-term probe over
  all 264 contexts returned zero detections for comfort grip, wrist straps,
  game card, SD card, kickstand, and power button at conf .10; only joy-con
  (76) and Switch console (16) were visible. The limit is source resolution
  before it is detector capacity; higher-resolution capture is required, not
  just a stronger detector, and z210 temporal/activity questions cannot be
  grounded by this capture.
- Held-out automatic questions (`scripts/spore_autoeval.py`) track dense
  detections and ask only about repeatedly seen objects. With 10 questions per
  clip: Cook localisation .90 / mean IoU .781 / 4.1 calls, Play .90 / .710 /
  5.9 calls, Switch .667 / .475 / 8.0 calls (any-instance .889 / .619). Labels
  are always present in the answer; the remaining error is choosing the wrong
  instance of a repeated object. Question generation is automatic, so these
  numbers are not tuned to a hand-written QA list.
- The four held-out Aria windows are now downloaded and scored; see the
  dedicated table above and `docs/research/DOMAINS.md`. The harness remains
  separate from the original four-clip development table so future changes can
  be checked for domain transfer. The current headline is 48/48 semantic
  agreement, loc@.30 .875, mean IoU .681, 4.46 calls/query, but semantic
  agreement is against the same dense detector that generated the questions.
- The store now has two tiers. `CapsuleStore.save(path, split=True)` writes a
  compact index plus a sibling `*_evidence/` directory; `load` resolves the
  references transparently. Current compact indexes are Cook .99 MB, Switch
  1.29 MB, Play 1.29 MB, z210-300 2.34 MB; evidence blobs are 2.12 / .67 /
  1.82 / 5.21 MB, for compact totals of 3.11 / 1.95 / 3.11 / 7.55 MB. An LLM
  can read the index without loading image payloads; query-time code loads
  evidence only when it needs pixels. Scene thumbnails are omitted because
  nearly every scene (188/189 on z210; all on the short clips) is within 0.5 s
  of a retained context; scene evidence resolves from that context.
  `research/spore/results/debug_cook/store.json` is a 3.9 MB **context-free
  ablation** store (0 contexts), not the compact benchmark; QA on it falls to
  .10. The compact QA point is `cook_300_split` (196 capsules, 47 contexts,
  6.34 MB), which reproduces the .70/7.9 headline.
- Capsule/scene crops use WebP q82; context keyframes stay JPEG. This cuts
  monolithic stores from 8.22 to 6.41 MB (Cook), 6.16 to 4.69 MB (Switch), and
  11.45 to 7.68 MB (Play) with identical QA. Recoding contexts to WebP is not
  safe: Cook semantic/loc@.3 fall .70/1.00 to .50/.50, so only the narrower
  crops use it. Lowering context JPEG quality to 70 saves only 6% but drops
  Cook semantic .70 to .60 and IoU .692 to .573. The view-bearing split
  evidence was 3.99 / 2.43 / 4.65 MB; compact evidence is 2.12 / .67 / 1.82
  MB. Downscaling contexts is also unsafe: 512 px wide saves 13.6%
  of Cook split bytes but drops semantic .70 -> .40, loc@.3 1.00 -> .50, and
  IoU .692 -> .425; 576 px still drops semantic to .40.
- View and scene pixels are optional (`include_view_images=False`,
  `include_scene_images=False`): views keep boxes and embeddings for routing,
  scenes keep embeddings for ranking, and contexts keep the pixels used for
  detection and evidence. This is the benchmark dump default now. It cuts the
  current split stores 38-48% (Cook 5.00 -> 3.11 MB, Switch 3.75 -> 1.95, Play
  5.98 -> 3.11, z210 13.35 -> 7.55) with identical QA and detector calls.
  `--view-pixels` and `--scene-pixels` keep those pixels; `--dump-split`
  writes index plus evidence blobs.
- Capsule eviction is not a free memory knob. Evicting Cook 196 -> 50 preserves
  all answers (.70 / 1.00 / .692) and 6.46 -> 4.86 MB, but calls rise 13.7 ->
  14.9; z210 300 -> 75 cuts 17.07 -> 12.35 MB, but calls rise 22.5 -> 24.0 and
  semantic falls .05 -> .025 (one question). Switch 300 -> 150 drops semantic
  .875 -> .75 because routing chooses a different context and loses the
  console's support phrase, despite unchanged loc/IoU. Keep capsules for
  routing and drop view and scene pixels instead. In the compact store,
  context evidence is the floor: 2.12 MB Cook, 5.21 MB z210.
- Sparse contexts are not a free win: in an earlier pre-WebP no-view ablation,
  1.0 s and 1.5 s
  context gaps save only 3-25% but reduce Cook loc@.30 from 1.00 to .75 (and
  1.0 s also Switch .75 -> .50). Keep `context_min_gap=0.75`; detector phase
  matters more than raw frame count.
- Query-time context sweep is also non-monotonic. On the Cook store, 1/2/3/5
  frames give loc@.30 .75/.75/.75/1.00 at 10.9/11.8/12.5/13.7 calls; on Switch
  the same sweep gives semantic .75/.75/.75/.875 and loc@.30
  .75/.25/.25/.75. Two or three frames fuse competing same-class instances into
  an unstable track, so fewer frames save calls but not reliably. Keep
  `context_sweep_frames=5`; use `--context-sweep-frames` only for ablations.
- Adaptive early exit does not work: a confidence/margin gate on 3 frames
  either expands every query (calls unchanged) or cuts calls only 13.7 -> 13.6
  while dropping Cook loc@.30 1.00 -> .75 and IoU .692 -> .664. Detector
  confidence is not calibrated enough to choose fusion depth safely.
- Prefetch makes denser sweeps cheap in detector calls but not in accuracy:
  z210 at 9 frames/+/-4 s gives IoU .834 vs .768 and 586 vs 599 calls; Play
  .545 vs .493 and 60 vs 73 calls; Switch is unchanged; Cook drops .692 -> .560
  and semantic .70 -> .60 because a wider window fuses competing instances.
  Default stays 5 frames/+/-2 s; `--context-sweep-window` is an ablation knob.



## Non-goals

- Do not tune to a single HoloAssist session.
- Do not replace Chronicle's graph or query semantics.
- Do not add a large VLM to every frame.
- Do not treat unverified captions as facts.

## First milestone

1. Implement `chronicle/perception/capsules.py` and a standalone `SporePerceiver`.
2. Build capsules from low-res frames, hand/motion proposals, and best views.
3. Implement query-time binding for object-location and object-identity questions.
4. Evaluate on Cook and HoloAssist 34 s first; use the 257 s z210 only as a
   diagnostic, not the objective.
5. Report compute and evidence metrics alongside QA.
