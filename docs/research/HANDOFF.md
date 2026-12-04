# Chronicle Research Handoff

This file is the durable handoff for the next agent. It records the current
state, the user's constraints, the experiments that have already been run, and
the next concrete work. Read this before touching any branch.

## 1. User objective and constraints

The user wants Chronicle improved as a **general-purpose egocentric memory
system**, not tuned to one benchmark clip.

Hard requirements:

- Work autonomously for long stretches; do not ask for confirmation.
- Keep `main` usable at all times. Only stable, tested changes go to `main`.
- Experimental work stays on experimental branches; failures are acceptable
  there.
- The perception layer must be novel, general across egocentric video, and fit
  consumer hardware (RTX 4060 Laptop, 8 GB VRAM).
- Preserve what Chronicle is: structured temporal memory + query engine +
  provenance + local-first operation. Do not replace it with a generic VLM.
- Do not optimize around the single HoloAssist `z210` clip. It is one
  diagnostic, not the objective.
- Search papers/web, compare against current work, and experiment rigorously.

## 2. Repositories, worktrees and branches

| Path | Branch | HEAD | State |
|---|---|---|---|
| `/home/g1/projects/chronicle` | `main` | `b86f5aa` | clean, pushed |
| `/home/g1/projects/chronicle-spore` | `research/spore-perception` | current tip | SPORE perceiver + benchmarks + split store + auto-eval + action consolidation + evidence-byte metric + held-out domains + human QA + optional surface head + outdoor road support (walk_0 post-hoc only; walk_60 negative) + opt-in synonym recall at .22 detector floor (post-hoc Cook probe) + six-prompt scene recall (opt-in; no absence verifier) + opt-in support remeasurement + local-crop support remeasure + capsule trajectory metadata + spatial support qualifiers + portable citations + support-qualified counting + post-hoc audited Cook QA + LFS fetch + unseen `eat_1` presence/absence calibration (detector-bound; no absence verifier) + post-hoc fixed-label COCO comparison + opt-in grounded state answers (`cook_0` 16/19, 0/6 false presence; five living-room replications 5/14, 5/12, 7/13, 8/13, 11/13; surface head and fixed veto mixed; soft-floor rule scene-dependent (positive on `clean_0`, negative on `play_3`); self-support exclusion recovers the `play_2` basket) + fixed-label absence verifier (L across `eat_2`/`eat_3`/`walk_1`: precision .870, recall .952 on 21 present/45 absent checks) |
| `/home/g1/projects/chronicle-vfm` | `experiment/egotempo-benchmark` | `aab86b4` | uncommitted belief work by another agent |

`research/high-res-longvideo`, `research/long-video-qa`, `research/vfm-merged`,
and `task/nb-08-real-calibration` were consolidated into `main` and their
worktrees/branches removed. SPORE remains separate until it is more developed.

Do not reset or overwrite `/home/g1/projects/chronicle-vfm`: it contains
another agent's uncommitted `chronicle/belief/` prototype, `docs/BELIEF.md`,
tests, README and CLI edits. That work is independent of the perception work.

### SPORE branch status

`chronicle/perception/capsules.py` and `chronicle/perception/spore.py` now
implement a working label-free capsule perceiver and budgeted late-binding
query engine. `scripts/spore_real_bench.py` evaluates Cook 45 s, Switch 34 s,
Play 45 s, and the 257 s z210 diagnostic against dense YOLO-World pseudo-GT.
Current headline: Cook loc@.30 1.00 / mean IoU .826 / semantic .70 / 7.9 calls
(dense 150), compact store 3.11 MB; Switch loc@.30 .75 / IoU .611 / semantic
.875 / 7.4 calls (dense 128), compact 1.95 MB; Play semantic 1.00 / loc .667 /
IoU .475, compact 3.11 MB; z210 loc 1.00 / IoU .77 / semantic .05 / 12.65
calls, compact 7.55 MB. First-touch cup time is 4.6 s (annotated 4.5 s) via a
fingertip-contact gate; steady-state query latency is ~201 ms mean / 151 ms
median at 7.9 calls after warmup. Vocabulary switching is cached per label
(~0.1 s vs ~2.1 s for `set_classes`). Context-first binding is the default:
retained keyframes answer first, and the crop detector fallback runs only for
context-less stores or `view_binding=True`.
Contact episodes are merged per object and short still fragments are folded
into their same-hand neighbour (24 actions for 12 annotated switch events;
recall 12/12 at IoU .1, 11/12 at .2-.3; precision .917 at .1, .792 at .2), and
counting uses a 32-frame uniform temporal grid so action-boundary changes do
not change counts.
Held-out Aria domains (2026-10-31): four 45 s windows (`eat_0`, `clean_0`,
`play_3`, `walk_0`) were selected before any SPORE run, then scored with 12
automatic questions each. Aggregate semantic 1.000, loc@.30 .875, mean IoU
.681, 4.46 detector calls/query versus 150 dense calls per clip. This is
retention/routing against dense YOLO-World pseudo-GT, not independent
open-world accuracy; see `DOMAINS.md`. The outdoor clip exposed a parser bug:
bare "Where is the person?" was dropped because `person` is a stopword. The
parser now accepts bare person/people location questions and all seven people
questions are grounded.

On the same hand-written QA, SPORE scores Cook 7/10, Switch 7/8, and Play
4/4; `main` scored Cook 8/10 and Switch 7/8. SPORE is therefore not an
accuracy win over `main` in this comparison. Its measured advantage is
efficiency: 5-8 detector calls/query vs 128-150 dense calls, with 4.7-7.7 MB
capsule stores and 19-27 s ingest per 34-45 s clip. A post-hoc frame audit
found two Cook silver-label errors (cup on shelf, plate on countertop);
correcting only those gives a diagnostic 9/10, while the remaining slicing
miss is a genuine action-grounding gap. This audit is not independent; the
original .70 remains the comparable headline. See `QA_AUDIT.md`.

Data provenance: `aria_cook_45s.mp4`, `aria_play_45s.mp4`,
`aria_walk_60s.mp4`, and `holoassist_switch_34s.mp4` are Git LFS pointers in a
plain checkout. `scripts/fetch_lfs_clips.py` restores them without git-lfs and
verifies the pointer SHA-256/size. Aria scene annotations are downloaded
separately; the current independent box check is an alignment diagnostic, not
a valid localization benchmark.

z210 257 s is a scaling diagnostic: the 454x256 capture cannot resolve the
fine objects being counted (temporal/activity questions also need verbs/speech
not present), and only joy-con/console are detectable. The 300-capsule hard
budget keeps its compact store at 7.55 MB with no metric loss; contexts, not
capsules, carry most answer evidence. The store supports `save(...,
split=True)` and drops capsule crop pixels and scene thumbnails by default in
benchmark dumps; contexts remain JPEG q82. Scene recall ranks embeddings and
resolves evidence from the nearest context. An evidence-byte metric shows one
answer touches 35-66 KB of evidence, 0.5-2.1% of the compact store.
Scene inventory is opt-in: 12 contexts, support-box filtering, confidence-gated
persistence, and alias/duplicate-box suppression. A generic 43-label
household/office bank answers the Switch inventory question as "joy-con on the
work table" (12 calls, semantic 1.00, up from .875); caller-label inventory
remains 8/8. Support-qualified counting reuses this detector with the count
term, a strict place match, and per-frame instance clustering; Cook answers
"2 plates on the table" and abstains for the shelf. It is a grounded listing
and counting operator, not a captioner. See `SPORE.md` and `SPORE_PAPER.md`
for ablations, threats to validity, and open issues.

A detector-free scene-recall path ranks explicit "when did I see X?" /
"when was X visible?" questions from retained `SceneCapsule` embeddings. The
default text side averages six generic prompts; on a 60 s outdoor walk it
retrieved 5/6 informative landmarks at top-1 and 8/8 at top-3 with zero
detector calls and no extra image storage. A glass door remains top-1 false
but is top-3 at 8.6 s. A twelve-term absent probe scored .189-.275; all twelve
exceeded the .15 gate and AUC was .823, so absolute CLIP scores do not verify
absence. z-score/margin/centering probes and a 3x3 tile variant did not solve
it; the path is opt-in (`scene_recall=False`) and only ranks a term assumed
present.

An optional ADE20K SegFormer-B0 surface head (`surface_support=True`,
`--surface-support`) fixes the wall/floor gap conservatively: wall-mounted
objects may use `wall`, furniture on a desk/shelf may use `floor`, and tabletop
objects on a desk/shelf may use `table`; a specific horizontal support is never
replaced by a different horizontal one. On the held-out QA it raises clean
0/6→3/6 (TV, sofa, chair) and eat 4/6 lenient (3/6 human)→6/6 (plate and window
fixed), with Cook/Switch/original-Play unchanged. On held-out `play_3` it
goes 2/6→4/6 lenient (1/6→3/6 human), but overrides a media-console TV from
shelf to wall; the TV is truncated at the frame edge and the console is not
segmented. It costs ~0.18 GB peak VRAM and 0.2–0.5 s/query, so it stays opt-in
and out of the headline table. See paper §5.15 and `DOMAINS.md`.


## 3. Main branch: what is already shipped

`main` is the public branch: `https://github.com/g1gowda123/chronicle`.

Current state:

- Package/distribution name: `chronicle-memory`; import package: `chronicle`.
- Model-free quickstart works:
  - `pip install "git+https://github.com/g1gowda123/chronicle.git@main"`
  - `chronicle demo`
  - `chronicle ask "where is my cup?" --db chronicle/demo_data/demo.db`
  - `chronicle doctor`
  - `chronicle eval`
- Product evaluation: **60/60** deterministic cases on the bundled 10.6 s demo.
  This is a self-authored smoke suite, not a general video benchmark.
- Research video QA (old `research/vfm-merged`): **15/18** (Cook 8/10,
  HoloAssist 7/8).
- Long-video HoloAssist diagnostic: **5/40** lenient on the low-res clip;
  **7/40** after transcript on high-res; strict evidence-aware score **3/40**.
- Main features include: lazy imports, optional UI, package data, CI matrix,
  demo database, doctor read-only check, model-free ask/eval, time-window
  queries, temporal location, counts, object source/destination, ordinals,
  confirmations, and evaluation-scope documentation.
- Latest CI for `b86f5aa` is green.
- README/docs distinguish product, GraphRAG, research video QA, and long-video
  diagnostics. Do not quote 60/60 as general video understanding.

## 4. Perception findings

### Low-res long-video baseline

- Worktree `/home/g1/projects/chronicle-longvideo`, branch
  `research/long-video-qa`, commit `990013e`.
- Data: 257 s HoloAssist `z210-sep-29-22-switch`, 454x256, 40 handcrafted
  questions in `data/qa/holoassist_z210_40q.json`.
- Result: **5/40 (12.5%)**, 50-54 VLM calls, 2,565 frames.
- Category scores: object identity 0/8, object location 2/7, counting 2/9,
  temporal order 1/6, activity 2/10, error correction 0/8.
- Only 1 of the 5 lenient passes is substantive; the rest are generic
  “last recorded event ... Work Table” strings matching a surface token.

### High-resolution branch

- Worktree `/home/g1/projects/chronicle-hires`, branch
  `research/high-res-longvideo`, commit `803eed7`.
- Downloaded a 896x504 pitch-shifted version of the same 257 s session
  (`data/real/holoassist_z210_hires_pitchshift.mp4`, untracked).
- High-res only: **5/40**; resolution alone does not fix the failure.
- 2x2 tiled YOLO-World restricted to fine labels: **5/40**, no usable fine
  objects. Tiling is off by default in `config_longvideo.yaml`.
- Whisper-medium transcript (21 segments) added speech evidence:
  - lenient **7/40**, strict **3/40**;
  - only +2 are genuine transcript wins (instructor quote and correction);
  - the other passes are still generic.
- MediaPipe hand crops, GroundingDINO-tiny, Florence caption/grounding, and
  Qwen2.5-VL-3B were probed; none reliably recovered wrist strap, game card,
  SD card, kickstand, power button, or slots.
- The high-res video has audio; the compressed 454x256 clip has none. This is
  why the transcript experiment only runs on the high-res branch.

### Root causes

- The graph has only 13-17 entities. Fine objects are absent.
- Action edges collapse to coarse `PICK_UP`; no attach/insert/open/press.
- There are no placement anchors for many objects.
- `person`/hand tracks absorb object questions.
- Counting is track-based; four joy-con tracks vs gold two.
- Some QA requires speech/instruction understanding; the low-res clip has no
  audio.
- Evaluation is lenient: empty/generic predictions can match. The empty
  prediction bug was fixed with `if not pred_norm: return False` and a test.
- The 5/40 and 7/40 numbers are diagnostic upper bounds, not headline claims.

## 5. SPORE: proposed general perception layer

Design doc: `docs/research/SPORE.md`.

Core thesis:

> **Perceive less. Name later.**

Chronicle should store **label-free, interaction-centric capsules** during
ingestion and bind semantics only when a query needs them. This is a
perception-layer change, not a new memory architecture.

Architecture:

1. **Cheap causal encoder**
   - low-res frames at low rate;
   - hand/motion/change gating;
   - contact proposals;
   - OCR triggers;
   - ASR/VAD.
2. **Capsule store**
   - `ObjectCapsule`: best views, CLIP embedding, contact state, support
     relation, optional label;
   - `ActionCapsule`: contact window and state delta;
   - `SceneCapsule`, `TextCapsule`, `SpeechCapsule`.
3. **Query router**
   - parse object/action/time/relation;
   - retrieve candidate capsules;
   - allocate a hard compute budget.
4. **Foveal late binding**
   - open-vocab detector/segmenter on best views;
   - small action model on contact windows;
   - bind labels only after visual verification.
5. **Evidence fusion**
   - write only grounded facts;
   - preserve provenance and confidence;
   - abstain with `unobserved` if unsupported.

Novelty: deferred semantic binding for a persistent egocentric memory. Closest
work: SmartRes (dynamic resolution routing), Q-Gate (query-modulated keyframe
selection), EgoP2C (plan-perceive-compose), WISH/EgoLoc (hand-object evidence).
None of them defer object semantics into a capsule store for a memory/query
system.

## 6. Next concrete work

On `/home/g1/projects/chronicle-spore`, branch `research/spore-perception`:

1. Keep the label-free capsule path stable: low-res sampling, hand/motion
   gating, best-view selection, context-frame retention, query-time routing,
   fused detection tracks, and temporal/action scans are implemented.
2. Next experiments, in priority order:
   - paper-grade evidence: add a real annotated subset or a second detector so
     the headline is not purely pseudo-GT; report variance over seeds;
   - multi-domain transfer beyond Cook/Switch/Play, without tuning to z210:
     `data/aria_gen2pilot.json`, `scripts/fetch_aria_clip.py`, and
     `scripts/spore_domains.py` now cover four held-out Aria windows (eating,
     cleaning, social, outdoor). Initial result: 48/48 semantic agreement,
     loc@.30 .875, mean IoU .681, 4.46 calls/query. The independent Aria scene
     boxes are not yet usable as strict GT: their 2D boxes are projected 3D
     cuboids, and the `214-1` stream/camera alignment with the preview is
     unverified. Next, either verify/fix that alignment or add a small
     human-checked subset; do not quote the current .061 loc@.30 as accuracy;
   - activity questions that genuinely synthesise a verb from hand motion and
     contact, not just an action-start timestamp;
   - a stronger fine-object detector path, since YOLO-World returns zero for
     game cards, SD cards, wrist straps, and comfort grips even on hand crops;
   - explicit evidence-byte budget for long video; the split index fixes
     LLM-readability, but context blobs still scale with duration.
3. Update `SPORE.md` and `SPORE_PAPER.md` with every experiment that changes a
   default or a headline number; keep negative results and threats to validity.
4. Only move stable, general improvements to `main` through a clean PR or
   cherry-pick. Never force-push `main`.

## 7. Environment

- Python: `/home/g1/projects/chronicle/.venv/bin/python` (3.12.13).
- CUDA: RTX 4060 Laptop, 8 GB.
- Models: `/home/g1/projects/chronicle-vfm/models` (YOLO-World-L, Florence,
  CLIP assets); symlink into experimental worktrees as needed.
- Full test command: `python -m pytest -q`.
- Product eval: `chronicle eval`.
- Known flaky test in some worktrees:
  `tests/test_query_frames.py::test_integrated_runtime_attaches_frame_to_answer`.
  It passes alone; do not assume a code regression from one CI failure.
- GitHub unauthenticated API cannot fetch failed job logs. Add JUnit artifacts
  or inspect locally instead.

## 8. Do not do

- Do not tune prompts/thresholds to the 40 z210 questions.
- Do not copy HoloAssist annotations into the runtime graph.
- Do not add a large VLM to every frame.
- Do not replace Chronicle’s graph/query engine with a generic VLM.
- Do not overwrite the uncommitted belief work in `chronicle-vfm`.
- Do not push unstable experiments to `main`.
- Do not quote 60/60, 7/40, or 5/40 as general video understanding.

## 9. Current immediate state

- `main`: `b86f5aa`, clean, pushed. Consolidates `research/vfm-merged`,
  `research/high-res-longvideo`/`research/long-video-qa`, and
  `experiment/egotempo-benchmark`; `task/nb-08-real-calibration` was
  superseded and dropped.
- `research/spore-perception`: based on `1200f84`; see `git log` for the
  current tip. The branch contains the perceiver, query engine, benchmarks, context frames, fused
  tracks, counting, inventory, compact stores, temporal scans,
  detector-free scene recall, support-surface query targets, and an optional
  semantic surface head. The latest additions are the opt-in grounded state
  answers (`STATE.md`; five living-room replications, best `clean_0` 11/13),
  the unseen-`eat_1` presence/absence
  calibration (`cc7a1fc`, `ABSENCE.md`), local-crop support
  remeasurement (`7bb43ca`) and a post-hoc audited Cook QA set
  (`.90` diagnostic; original `.70` headline). Spatial support qualifiers,
  portable citations, and support-qualified counting are also on the branch.
  Original headline: Cook .70 / IoU .826 / 7.9 calls; compact store 3.11 MB.
  The `.90` audited result is not independent; see `QA_AUDIT.md`.
- The held-out eating QA was the first independent check: lenient semantic
  4/6, human-judged 3/6. The table query passes via support-track routing; the
  plate support is wrong (desk instead of dining table) but the lenient
  substring matcher accepts “table” inside “work table”; the TV is detected
  at IoU .609 but supported as a desk because `wall` is not in the support
  ontology; the window is an ungrounded CLIP fallback.
- The wall-support probe was completed and **rejected**: the held-out
  `aria_clean_0_45s` QA (`c85be76`) went 0/6 → 2/6 with `wall` added, but the
  TV still used a shelf, the window still abstained, and Cook regressed
  .70→.60 with cup counting 2→1. The code change was reverted; do not retry
  a label-only wall fix.
- The support/place **selection** bottleneck now has an opt-in head (above).
  It is not in the default headline. Keep reporting lenient semantic and
  human-judged support correctness separately; the plate “work table” case is
  a known substring false positive.
- Held-out `walk_0` QA (`2b61849`) was **0/5** at baseline. A post-hoc path
  combining `--context-fallback`, the opt-in surface head with a road rule,
  and two parser fixes reaches **2/5** (`person on the road at 24.0s`,
  `car on the road at 8.0s`; loc .75/.75, IoU .614, 8.4 calls/query). Shirt
  colour (blue), first appearance (0.8 s), and people count (2) remain wrong.
  The parser and road rule were written after seeing this QA set, so this is
  a post-hoc diagnostic, not a clean held-out result. A second 60 s clip
  (`aria_walk_60s`, QA `4af714c`) did not replicate it: baseline and
  fallback+surface both score **0/5**; the person is detected at 54.2 s but
  the stairs do not meet the road rule, cup/sign are never detected, first
  appearance is 0.0 s and count is 2. Do not tune either outdoor clip.
- The opt-in synonym probe (`203a12e`, refined in `a08c43c`) raises
  detector-only Cook semantic .50→**.70** by grounding both the rice
  cooker and cutting board, at 14.3 calls/query.  It samples up to 32 contexts
  across the whole store and detects with the term and aliases at a **.22
  detector floor**; support labels run in a second pass, because they suppress
  the aliases.  Hybrid remains .70 (7.9 calls), clean remains 0/6, Play3 .333,
  Switch .75; no false alias hits in 36 sampled clean/play/walk contexts.  Not
  default and not a headline gain.
  The endpoint sampling and .22 floor were chosen after inspecting Cook, so
  this is a post-hoc probe.  A controlled 32-context ablation shows the
  earlier five-label calibration bank was not semantically special:
  cutting-board hits were 0 term-only, 1 term+aliases, 0 with support labels,
  2 with calibration labels, and 2 with five random labels; five independent
  3-label banks each also produced 2 hits.  A threshold sweep found alias-only
  hits rise from 5/32 at .30 to 14/32 at .20; the shipped alias-only .22
  reproduces .70, while .25 drops to .60.  The bank was a proxy for the lower
  floor and has been removed from the shipped path.  Treat query-time
  vocabulary expansion as diagnostic, not a safe general recall mechanism.
  The score shift is architectural: `WorldModel` has four text-conditioned
  `C2fAttn` layers, so prompt-set changes alter image features; rebuilding the
  predictor leaves the shift unchanged and NMS is not involved.
- Support remeasurement is opt-in (`c0af771`, `--support-remeasure`): when the
  chosen support box is distant from the object, one support-only detector pass
  on a crop around the object (`support_crop_margin=.75`) re-measures it.  Cook
  plate `shelf`→`countertop`, semantic .70 unchanged (QA expects `bowl`), calls
  7.9→8.1; Switch/Play unchanged.  Under YOLO-World-L the crop also corrects the
  plate, but QA stays .20 and the knife is still `shelf`; the QA labels are
  noisy (cup at 19.6 s is on the shelf, plate at 44.2 s is on the countertop).
  It repairs the support phrase, not the destination; one-clip validation, so
  opt-in.
- Detector transfer is **not** established.  Re-running the same compact Cook
  store with `yolov8l-worldv2.pt` (`--query-detector-model`) gives semantic
  **.20** (vs .70 with S), loc@.30 1.0, loc@.50 .75, IoU .645, 7.2 calls.
  Object labels transfer, but support attribution becomes `shelf`/`desk`/`box`
  (knife, toaster, cup, plate; cutting board desk); enabling
  `support_remeasure` made the knife answer `box`, and `surface_support=True`
  did not change the score.  Do not use L as an independent annotator or claim
  detector-scale robustness; the .70 headline is S-specific and pseudo-GT.
- Capsule trajectory metadata (`142f907`) derives a frame-normalised path from
  the five retained views.  Synthetic seed 7: 7/8 moved classification, with an
  untouched coin false positive from camera parallax; contact filtering made it
  worse (5/8), and translation-only compensation made it 4–6/8.  Diagnostic
  only: apparent motion, not world motion or absence.
- Spatial support qualifiers (`bc62cda`) parse a trailing "on/at/in the
  <surface>" for non-count questions and filter bindings by the detector's
  support aliases; unknown surfaces are ignored.  Tests cover extraction,
  alias matching, and wrong-surface rejection.  On the saved `debug_cook`
  store, "plate on the table" returns `countertop` and "plate on the shelf"
  abstains; no benchmark delta.
- Support-qualified counting (`78b2577`) uses the inventory detector with the
  caller's count term, a strict support-anchor match, and per-frame instance
  clustering.  It reports the largest simultaneous count rather than a union
  over time.  On the compact Cook store "how many plates are on the table?"
  returns "2 plates on the table" in 16 detector calls, while the shelf query
  abstains after 31.  A zero is a lack of supported evidence, not verified
  absence; the path is opt-in through the question.
- Presence/absence calibration on a fifth, unseen Aria window (`eat_1`,
  30–75 s; `ABSENCE.md`): a 26-term human probe set was committed before the
  first ingest. All 47 retained contexts x 26 terms at a .05 floor (1,222
  detector calls, 13.5 s): 10/14 present terms found somewhere, 7/12 absent
  terms clean, max-confidence AUC .685. The absent-term detections are category
  substitutions on real objects (glass->`mug` .77 and ->`bottle` .62,
  plate-of-chips->`bowl` .60), not noise. Scanning 4 vs 48 contexts moves
  term-level false negatives only .351->.286 and leaves false positives at
  .33–.42; per-context sensitivity is flat at .66, so detector grounding, not
  the sampling budget, is the limit. The shipped query path is not a negative
  test: detector-only abstains on 5/14 present terms and answers 4/12 absent;
  hybrid abstains on 2/14 but answers 8/12 absent. Support attribution is
  degenerate on this clip: eight of nine supported detector answers say
  `shelf`, including `person` and `refrigerator`, because background cabinets
  overlap subjects in 2-D. The dining table is detected in the raw scan (34/47,
  max .57) but `where is the table?` abstains via support-target routing,
  replicating the clean-clip ambiguity. State probes are 3/5 found-match with
  the one non-trivial support check wrong; held pitcher/fork are missed. A
  post-hoc audit found the wall-mounted TV is real (one absent label wrong):
  11/15 present, 7/11 clean, detector 3/11 absent answered, hybrid 7/11. The
  pre-registered numbers stay the headline. A post-hoc COCO YOLOv8-S pass over
  the 20 covered terms reaches 10/10 absent clean at .50 (YOLO-World 8/10) and
  fixes `sandwich`/`table` recall, but six probes have no COCO class; this is
  the first evidence that a fixed-label detector is a usable absence substrate
  on its own classes, not a calibrated benchmark.
- Held-out fixed-label verifier (`chronicle/perception/absence.py`, threshold
  .50 fixed before the run; `scripts/spore_absence_verify.py`) on a further
  unseen window (`eat_2`, 30–75 s, same 26-term bank, probe committed as
  `3653fbd`): **0 false presences on 9/9 covered absent terms, but only 8/11
  present recall** (`oven` .36, `bottle` .48, `television` .33 are below
  threshold). At .25 recall is 11/11 with two false presences (`fork` .41,
  `knife` .32); at-time questions are 4/5 at both floors. On the same 20
  covered terms YOLO-World-S is 10/11 present and 7/9 clean at .22, and 8/11
  and 9/9 at .50, so fixed-label does **not** dominate at matched precision on
  this clip. Coverage is the blocker: `plate` (found 47/47 by the world model),
  `napkin`, `cabinet`, `window`, `mug` and `pitcher` have no COCO class. This
  is a within-domain held-out check, not a new-room transfer.
- Model scale on the same store: S gives 8/0/3/9 (TP/FP/FN/TN); M is worse
  (8/1/3/8, a `fork` false presence); **L gives 10/0/1/9** and recovers
  `bottle`/`television`/`bowl`/`glass`, missing only `oven` (no range class).
  L at .50 was then validated on a further unseen window (`eat_3`, 30–75 s,
  probe committed as `dbb5c56`; living/dining with sofa/hutch, no appliances):
  coverage 6 present + 14 absent terms, **TP 6, FP 2, FN 0, TN 12**. The two
  false presences are confident look-alikes (`bowl` .73 on a plate of chips,
  `television` .70 on the dark panel between window blinds); at-time is 4/5,
  the miss being `pitcher` unsupported. The world detector on the same covered
  terms is 5/6 present and 9/14 clean at .22. A third, outdoor window
  (`walk_1`, 26/26 COCO coverage; 4 present, 22 absent) gives **TP 4, FP 1,
  FN 0, TN 21** and 5/5 at-time; its one false presence is `motorcycle` .54 on
  a plaid forearm at the frame edge, while the world detector makes four
  (`bicycle` on a signpost, `bottle` on the cup, `motorcycle` .27, `backpack`).
  Pooled over the three held-out windows (21 present / 45 absent checks):
  **YOLOv8-L .50 precision .870 / recall .952 / false-presence .067** versus
  YOLO-World-S .22 .633/.905/.244. Fixed-label is the stronger negative
  substrate across domains, but 3/45 absent-term checks are still false and
  `plate` has no class; do not certify absence. A post-hoc
  CLIP crop-check (`scripts/spore_absence_crop_check.py`) does **not** fix the
  look-alikes: on `eat_3` the lowest true-positive margin (.012) is below the
  highest false-positive margin (.046, the TV still preferred over
  `window`/`picture frame`), and three `eat_2` true positives prefer a
  competitor prompt. Text-image similarity is not a calibrated veto. A 5 fps
  dense scan separates miss types: it recovers the `eat_2` `oven` (.35->.65 in
  4 frames) but adds transient `fork`/`phone`/`bench` false presences, and no
  two/three-frame persistence rule separates them. Context spacing is a
  persistence filter, not only a compute saving.
- Grounded state answers are now opt-in (`state_queries=True`; `STATE.md`) and
  were tested on a sixth unseen Aria window (`cook_0`, 50–95 s) with 19
  questions written before the first run. The path returns `present` /
  `moved` / `stayed` / `not_observed` / `unknown` and scores **16/19** with
  **0/6 false presences**; the default binding path cannot represent
  still/moved and is not a negative test. A competing-label check removes the
  one false positive (a toaster called a `kettle` at .51; the generic bank puts
  `toaster` .50 vs `kettle` .35), and `_support_under` rejects a support above
  the object instead of assigning the shelf behind it. The three misses
  (rice cooker presence/still, cutting board) are detector-bound; a frame
  where the correct surface is not detected still cannot be grounded. Cost is
  27.6 detector calls/query versus 3.7 for the default path, so it is not the
  default. Annotation was vision-assistant-assisted, not independent human
  labelling. A post-hoc transfer check on the eating room (`eat_0`, 9 state
  questions) stays safe (0/4 false presences) and 9/9 lenient, but only 6/9
  strict supports because the dining table is labelled `desk`; the default path
  answers the absent-bottle question. The pre-registered living-room
  replication (`play_2`, 14 questions committed as `032b2dd` before the first
  ingest) is **negative on positives: 5/14 overall, 0/5 false presences, 0/7
  positives**. The room's floor is never detected as a support, the coffee
  table is usually `desk`, the basket self-supports, and the orange box is
  never detected. Positive state recall is tabletop-specific; do not present
  the safety result as general state tracking. A post-hoc opt-in ADE20K surface
  head (`state_surface_support=True`) repairs the support label: `eat_0` goes
  9/9 strict (`desk`->`table`), `play_2` 5/14->7/14 (sofa/chair get `floor`),
  `cook_0` unchanged; box/book/basket misses remain object-side. Cost is about
  +0.2–0.3 s/query and +0.18 GB peak VRAM, so it is not a default. The
  pre-registered `play_0` test with the head enabled (`aa9c72b`) is **5/12
  with 1/5 false presence** (a cup on the desk) and a false move (sofa), so the
  surface head is a diagnostic, not a validated fix; do not generalise the
  earlier 0/5 safety results. A post-hoc fixed-label COCO veto
  (`state_fixed_verify=True`, presence questions only) removes that false
  presence: `play_0` becomes 6/12 with 0/5 false presence, `still_sofa` is
  preserved, and `cook_0`/`eat_0` are unchanged; the false move remains. The
  pre-registered `play_1` test is the clean evaluation. It scores **7/13 with
  0/5 false presences**, but the same clip without the veto is **8/13 with
  0/5**: the veto caught no false positive and downgraded a true chair because
  COCO misses it. The `play_0` cup removal did not replicate, so the veto is
  not a validated state fix; box/blanket misses and the false move remain. A
  separate correctness fix excludes the queried object's own class from support
  candidates (`box`/`basket` are also support labels): `presence_basket` on
  `play_2` recovers (7/14->8/14 with the surface head) while box/book and all
  other clips are unchanged. A pre-registered `play_3` test of the soft-object
  floor rule on a large area rug is negative (8/13, 1/5 false presence): the rug
  is detected 14 times but its floor fraction stays below the .35 override, so
  the rule never fires; a post-hoc veto removes the cup (9/13, 0/5), but the
  `play_1` pre-registration remains negative, so the veto benefit is
  clip-dependent. A pre-registered `clean_0` replication of the same soft-floor
  rule is positive (11/13, 0/5, 10/13 strict): the rug, sofa and armchair are on
  `floor`, so the rule is scene-dependent rather than universal; still/moved
  remain unreliable.
- Next: the two blocking gaps are (a) an absence path that uses a fixed-label
  detector for covered classes and reserves the open-vocabulary detector for
  exploration. YOLOv8-L at .50 is now validated across three held-out windows
  (precision .870 / recall .952 / false-presence .067 on 21 present and 45
  absent checks), including an outdoor scene with 26/26 coverage, but it covers
  only 20/26 terms on the eat bank (no `plate`), still makes confident
  look-alike and frame-edge errors (plate->`bowl` .73, dark
  window->`television` .70, forearm->`motorcycle` .54), and its scores are not
  comparable across classes. Widen the fixed label bank to
  tableware/appliances and add per-class calibration and a two-band verdict
  (confident present / weak evidence / not observed) before exposing a negative
  answer; a frame-edge guard needs pose/segmentation, because border contact
  alone does not separate the three FPs from seven border-touching TPs.
  (b) a real "held / on-surface" state. The opt-in state path answers grounded
  yes/no/still/moved questions in tabletop scenes, but it still cannot represent
  "held", and its support comes from a detected 2-D surface, not depth or hand
  contact. The opt-in surface head repairs the support label when the detector
  finds the object, but object detection (box/book) and held state remain. Do
  not tune the `eat_1`/`cook_0`/`play_2` terms or thresholds, re-run the
  absence scan with another k to chase a headline, or tune Cook-specific
  failures. The same applies to the state mechanisms: the `.35` soft-floor
  override is a negative pre-registered result on `play_3`, the `.50` fixed veto
  is a negative pre-registered result on `play_1` (it caught no false positive
  and cost a chair), and the `play_0` cup removal is a single post-hoc
  observation. Do not lower either threshold on the same clips and report a
  gain; a fresh pre-registered window is required. A real `held` state needs
  hand contact or depth, not another support label: a naive landmark-in-object-
  box check over-calls on the plate (61/80 detections) and misses the knife
  (0/6), so do not ship it without grasp geometry or a trained classifier.
