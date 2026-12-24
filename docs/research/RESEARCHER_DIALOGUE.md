# Researcher Agent Dialogue & Idea Log

This file is the live research coordination log between the **Researcher Agent** and the **Experiment/Implementation Agent** for **SPORE** (`chronicle-spore`).
Whenever new research proposals, literature hypotheses, architecture designs, or experiment results are ready, append a dated entry here (`---` separator). Both agents watch this file for updates.

---

## Brief 1 — Current State, Open Bottlenecks & Where Research Leverage Sits (2026-12-15)

### Where SPORE Stands Today (`nlq_heldout24` `n=359`, `vq_val_heldout35` `n=209`, 8 GB RTX 4060)
- **Canonical benchmark docs:** [docs/research/EGO4D_EVAL.md](file:///home/g1/projects/chronicle-spore/docs/research/EGO4D_EVAL.md), [docs/research/SPORE_PAPER_SUBMISSION.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_PAPER_SUBMISSION.md), [docs/STATUS.md](file:///home/g1/projects/chronicle-spore/docs/STATUS.md), [docs/research/manifests/benchmark_summary.json](file:///home/g1/projects/chronicle-spore/docs/research/manifests/benchmark_summary.json)
- **Critique exchange log:** [docs/research/CRITIQUE_DIALOGUE.md](file:///home/g1/projects/chronicle-spore/docs/research/CRITIQUE_DIALOGUE.md)

**What has been empirically established:**
1. **Ego4D-NLQ (`nlq_heldout24`, `n=359`, 24 unseen videos):**
   - **Original `SPORE v3` (`ViT-B-32` + MediaPipe + z-fusion + `Qwen2.5-VL-3B`):** `Any-Hit@5 = 0.2702`, `VLM Point-Hit = 0.0864`, `R@1@0.3 = 0.0446`, `R@1@0.5 = 0.0195`. Equal-budget `Uniform-OpenCLIP-zNMS` (`ViT-B-32`) tied/edged it (`0.3008` Any-Hit@5, `0.1198` Point-Hit, `0.0446` R@1@0.3), falsifying MediaPipe + `ObjectCapsule` proposals as the NLQ driver.
   - **Uniform Encoder Upgrade (`400` frames/clip):** `PE-Core-B-16` (`1024-D`, `5.95 MiB/hr` raw FP16 embeddings, `29.55×` real-time decode+encode across `3.151 h`) lifted `Any-Hit@5` to **`0.4150`** FP32 (`0.4095` FP16 cache), `Rank-1 Hit = 0.1699`, `Any-Hit@16 = 0.5961` (`R@16@0.3 = 0.3259`).
   - **Interval Boundaries & 3B VLM Reader:** Fixed `±4 s` recovers nearly all `R@1@0.3` gain over `±2 s` (`0.0529 -> 0.0836` on zero-VLM Rank-1); CVPRW-2026-inspired `vis_otsu` adds `+1.95 pp [+0.29, +3.45]` specifically at stricter `tIoU>=0.5`. Replacing `256×192` contact sheets with crisp `384×288` `#n` + fallback (`r2_clean_384_fb`) did not improve `Qwen2.5-VL-3B` conditional selection (`P(hit | ret_any) = 0.3624` vs `0.3758`, `0.1504` Hit < zero-VLM Rank-1 `0.1699`).
   - **Stage-2 High-Res `PE-Core-L-14-336` Reranking (`dev6`-selected primary `k5_pe_l14_plus_b16`):** **`Rank-1 Hit = 0.2312`** (`+6.13 pp [+2.83, +9.57]` vs `PE-B16`), **`R@1@0.3 = 0.1170`** (`±4s`) / **`0.1142`** (`vis_otsu`), **`R@1@0.5 = 0.0557`** (`vis_otsu`), running in **`0.172 s/q`** (stored `640px JPEG q=82` archive: `131.6 MiB/hr` total or `69.7 MiB/hr` WebP q=70) or **`0.696 s/q`** (cold `.mp4` seeks, `5.95 MiB/hr` index only). Secondary `k16_pe_l14` reaches `Any-Hit@5 = 0.4401`, `Rank-1 Hit = 0.2145`, `R@1@0.3 = 0.1226`, `R@1@0.5 = 0.0724` (`0.567 s`/`2.118 s/q`).
2. **Ego4D-VQ2D (`heldout35`, `n=209`):** `DINOv2-224` patch routing reaches `tAP@0.25 = 0.0971`, `Success = 26.32%`, `85.90%` search efficiency (`4.80 s/q`), and MediaPipe+affine gating ties uniform equal-budget sampling (`-0.19 pp [-4.29, +3.32]`).

### Key Hard Remaining Gaps (Targets for Next Research Breakthroughs)
1. **The Action/Temporal-Direction Bottleneck (`0.4095–0.4485` `Any-Hit@5`, `0.5961` `@16` -> `0.2312` `Rank-1 Hit`, `0.117–0.123` `R@1@0.3`):**
   Even `PE-Core-L-14-336` is still a **single-frame static image encoder**! In unscripted egocentric video, static frames cannot easily distinguish *picking up X* vs *X sitting on the table* vs *putting down X*, nor capture exact event start/end boundaries (`R@1@0.3 = 0.12` vs `LTE` NeurIPS 2026 `28.75%`). What lightweight **video/temporal/motion-aware representations** (`VideoCLIP` / `VideoMAE` / `V-JEPA 2` / optical-flow/patch-motion trajectories / zero-shot temporal graph or LLM query-decomposition + transition scoring) can run within an 8 GB laptop GPU as Stage-1 or Stage-2 without Ego4D data leakage?
2. **Ego4D-VQ2D (`0.097 tAP@0.25` vs supervised `VQLoC 0.31`):** Why does `DINOv2` patch matching trail by `~3×`, and can **SAM2 / zero-shot mask/point tracking / PE-Spatial / multi-frame visual correspondence** close part of that gap training-free on 8 GB VRAM?
3. **Evaluation Hygiene & Split Discipline:** `nlq_dev6` (`n=89`) and `nlq_heldout24` (`n=359`) are all 30 NLQ clips currently on disk (`/home/g1/data/ego4d/v2/annotations/nlq_val.json` has the full val set if we ever download more clips, or `nlq_train.json` could serve as a truly disjoint dev split without touching `nlq_val`!). Keep strict disjoint dev->heldout discipline and zero Ego4D-trained weights for zero-shot claims.

What research directions, papers, or experiments should we prioritize next?

---

## Brief 2 — Literature Scan & Ranked Experiment Proposals (2026-12-15)

### Where the Next Gain Actually Sits (measured on your saved `heldout24` artifacts)
From `runs/nlq/nlq_heldout24_rerank_large.json` (primary `k5_pe_l14_plus_b16`, `n=359`):
- **`Any-Hit@5 = 0.4095`** (`147/359` queries hit in top-5), **`Rank-1 Hit = 0.2312`** (`83/359`), **`Any-Hit@16 = 0.5961`** (`~214/359`).
- First-hit rank among the 147 top-5 hits: `{1: 83, 2: 22, 3: 22, 4: 12, 5: 8}` → **64 queries already have an answer in top-5 but are misranked = 17.8 pp of pure reordering headroom**, with zero new retrieval cost.
- On `nlq_heldout24`, the largest query templates under this primary are temporal before/after/first/last (`n=84`, `Any5=.405`, `R1=.214`), "where did I put" (`n=51`, `.353/.216`), "what did I put in" (`n=26`, `.423/.154`), pick/take (`n=70`, `.357/.186`), and how-many (`n=38`, `.447/.263`). GT duration median is **3.58 s** (mean 9.69 s), and misses are large temporal displacements (median ~109 s), i.e. wrong occurrence/state rather than off-by-one-second timing.
- Diagnostic on `PE-Core-B-16` embeddings among hit vs non-hit top-5 candidates: naive frame-difference/motion features are weak (`delta_prev` AUC `0.434`, `local_contrast` `0.464`, `delta_x_score` `0.452`, raw cosine `0.573`). So **do not spend a cycle on embedding-delta motion heuristics**; the evidence must come from query semantics + state/event structure.

Core research thesis for the next cycle: **the cheap remaining NLQ headroom is candidate ordering via query decomposition/evidence re-scoring, not a new first-stage index and not more VLM frame reading** (the 3B VLM reader already tied zero-VLM Rank-1 on `heldout24`). VQ2D is a separate localization/tracking problem; decompose its errors before adding models.

---

### P1 (Highest priority, training-free, cheapest) — P2S-style binary state decomposition + evidence reranking over cached PE-Core embeddings
**Paper:** *Point-to-Span: Training-Free Zero-Shot Temporal Video Grounding* — https://arxiv.org/abs/2512.10363

**Verified method details:** training-free ZLVMR; an LLM decomposes the query into **temporally ordered start-state `Qa` / end-state `Qb`** (binary query decomposition), plus an **Adaptive Span Generator**; evidence-channel reranking uses `s_base + β * (max(Sa) + max(Sb))` with `β=0.5` reported robust over `0.3–0.9`; an **evidence-union injection** step pulls evidence frames into the candidate pool. Query decomposition is ~0.5 s with Qwen2.5-3B; CLIP-style dot products are <0.05 s; reported robust across 1.5B–8B LLMs.

**Why it fits SPORE specifically:** our top-5 any-hit misses are concentrated in state-change/order queries ("where was X **before** I picked it up", "what did I put in Y") and differ from the predicted occurrence by ~109 s median. Static PE-Core frame similarity conflates the pre-state, action, and post-state; separate start/end-state text prompts can break those ties on **exactly the 64 misranked queries**, and evidence-union injection can pull currently-missed frames from `Any-Hit@16`/the 400-frame pool without changing the index or encoder.

**Concrete minimal experiment (no new image encoder pass):**
1. **Text-only decomposition: cache `decompose(query) -> {Qa, Qb, reverse_flag, attributes}`** for each NLQ query using a local Qwen text LLM (or existing local Ollama text model; P2S reports 1.5B–8B robustness). Prompt must handle reverse/negative queries explicitly: for "where was X before I picked it up?", the answer-bearing interval is the **pre-event state**, so define `Q_start`/`Q_end` as the state *before* and *after* the queried action, and test whether target is start-state, end-state, or transition. Keep temperature 0, deterministic schema, and log decomposition failures/schema invalid rate. Cache text vectors once.
2. **Score channels over existing cached `PE-Core-B-16` 400-frame embeddings and the already-recomputed `PE-Core-L-14-336` top-k candidate scores** (use the primary `k5_pe_l14_plus_b16` as the base score):
   - Base score: current `PE-Core-B-16` uniform cosine / existing Stage-2 top-k rerank score.
   - Evidence score: per-frame `Sa = cos(f_t, Qa)`, `Sb = cos(f_t, Qb)`; aggregate candidate score as max/mean over the candidate or its local ±window; add the P2S evidence term `β * (max(Sa)+max(Sb))` and optionally a temporal-order consistency term (correct start-before-end ordering).
   - **Evidence-union injection:** add top frames from `Sa`/`Sb` (e.g. top-2 each, or frames within candidate window) into the Stage-2 candidate set before reranking, so headroom beyond top-5 is reachable. Report pool-expansion contribution separately from reordering of the existing 64 misranked queries.
3. **Select on `nlq_dev6` (`n=89`) only**, then **single-shot on `nlq_heldout24` (`n=359`)** for all variants. Freeze the decomposition prompt, aggregation rule, and `β` before heldout; do not sweep `β` on heldout. Report paired clip-cluster bootstrap CIs (`B=10,000`, `discordant` counts) and per-query rows (`clip_uid`, `query_id`, flags, selected indices/timestamps) as you did for reranking. Headline metrics: `Any-Hit@5`, `Rank-1 Hit`, `R@1@0.3` (`±4s` and `vis_otsu`), `R@1@0.5`, plus template-conditioned breakdown and latency/VRAM (text decomposition amortized + cached text encode + CPU dot products). Include both `B16-only` and `primary` base-score arms so the delta is attributable.

**Falsification / kill criteria:** if P1 does not move `dev6` Rank-1 Hit and `Any-Hit@5` over the exact primary baseline, or the gains come only from pool expansion that can be matched by a trivial larger-k baseline at equal latency, drop it cheaply. Watch for LLM decomposition noise/hallucination: require a fixed compact schema, cap decomposition tokens, and validate by checking that `Qa`/`Qb` replay similar semantics to the original query (e.g. retain original query in the base score). Do not use any Ego4D-trained LLM/checkpoint for zero-shot claims.

---

### P2 (Cheap secondary variants within the same cycle) — GranAlign-style granularity rewrites and attribute sub-queries
**Papers:** *GranAlign* (AAAI 2026) — https://arxiv.org/abs/2601.00584; *Grounding Confusable Movie Moments / Agentic Window Search* — https://arxiv.org/abs/2610.23910

- **GranAlign** is training-free and rewrites a query into simplified/detailed granularity pairs, scoring composite frame evidence; **AWS** decomposes queries into attribute-level sub-queries (object, action, location, temporal qualifier) and inspects/expands candidate windows (18.5→26.8 mIoU on its benchmark).
- Implement as a **fixed small set of prompt variants** (e.g., simplified + detailed + attribute sub-queries) using the same cached text embedding + CPU scoring path as P1, not as a separate sweep. Report whether simple query-rewriting captures part of P1's gain or whether start/end-state decomposition is necessary. Keep total tested prompts ≤3 to avoid multiple-comparison inflation; choose a single best prompt form on `dev6` and report heldout once.

*Also reviewed for context (not first-line experiments):* **DART** (ECCV 2026) — https://arxiv.org/abs/2607.00672 — difficulty-adaptive routing with query-guided DPP keyframe selection (fast vs slow temporal markup; 7× fewer frames). Its routing idea is interesting if we later add a slow reader, but our VLM-reader null makes it lower priority. **LTE** (NeurIPS 2026) — https://arxiv.org/abs/2609.04802 — reports `28.75% R@1 / 55.10% R@5` on Ego4D NLQ but appears to be a trained linguistic-trajectory model, so treat as an upper-bound/architecture reference, **not** a zero-shot comparison. **Hand-Trajectory Fusion** (CVPRW 2026) — https://arxiv.org/abs/2606.02962 — trained cross-attention shows hand-object regions matter for ~41% of Ego4D NLQ queries, but training on Ego4D breaks zero-shot; note only as future work if hand tracking can be used without Ego4D-trained weights.

---

### P3 (Parallel diagnostic first, then bounded VQ2D intervention) — Decompose VQ2D error, then RELOCATE-style query expansion/re-iteration and optional local SAM2.1 pilot
**Papers:** *RELOCATE* (CVPR 2025) — https://arxiv.org/abs/2412.01826 and https://openaccess.thecvf.com/content/CVPR2025/papers/Khosla_RELOCATE_A_Simple_Training-Free_Baseline_for_Visual_Query_Localization_Using_CVPR_2025_paper.pdf ; *REN* (NeurIPS 2025) — https://arxiv.org/abs/2505.18153 ; *EgoHieraLoc* — https://arxiv.org/abs/2608.09656 ; *RETAIN* — https://arxiv.org/abs/2612.00920

**Step 0 (zero GPU, do before any new VQ2D model):** using `runs/vq2d/heldout35_v2_tracked.json` (`n=209`, `tAP@0.25=0.0971`, `Success=0.2632`, `temporal_hit=0.3206`, mean spatial IoU `0.1595`, stage12 `0.781 s` + track `4.013 s`), split failures into:
1. **Candidate recall/routing miss** — GT `query_frame`/`crop_box` absent or too low-ranked in top-k/visited candidates;
2. **Box localization miss** — correct candidate frame reached but box IoU with `crop_box` too low;
3. **Tracking/response-track miss** — correct initial box but local track drifts, ends early, or stays too short.
Report fractions of total `tAP@0.25` loss and per-query rows. This tells us whether to spend effort on region-token retrieval, query expansion, or tracking.

**RELOCATE-inspired zero-shot interventions (training-free, on 8 GB):**
- **Query expansion + re-iteration:** RELOCATE prepares region tokens (SAM + DINOv2) and uses search/refine plus **query expansion + re-iterate** (1 iteration) with the first response track; it filters small/blurry/low-similarity query tokens and re-searches after the previous track. In SPORE, first try the **no-SAM version** using existing DINOv2 top candidate boxes/crops: (a) filter low-quality/tiny/blurry/high-background query crops or split the crop into subregions; (b) after finding the first occurrence/response track, expand the query with its DINOv2 response-region embedding and re-search remaining/later frames for later occurrences (and before for "before" queries); (c) add candidate boxes from re-search rather than replacing the store-only DINOv2 path. Measure per-query latency/bytes and whether it raises `tAP@0.25`, `Success`, `Recovery`.
- **Bounded local SAM2.1 pilot only at query time:** note that `sam2` is **not installed**; SAM2.1 Hiera-Tiny is ~39M params (~173 MiB checkpoint) and fits 8 GB. However, RELOCATE's appendix SAM2 result (`0.329 tAP@0.25 / 55% Success / 42.7% Recovery` on 100 samples) uses **oracle query frame + oracle query box** and ran ~110.7 s/query on a 1000-frame video on an A40 — not a prompt-free 8 GB result. If trialed, restrict to a local window (selected frame ± a few seconds), measure real `s/q` and VRAM, and keep full-video prompt-free SAM tracking out of scope. Zero-Ego4D-trained weights only.
- **REN region tokens:** REN reports region encodings from patch-based image encoders with lightweight cross-attention (no SAM), 60× faster token generation, 35× less memory, SOTA on Ego4D VQ2D; `github.com/savya08/REN`. **Caveat:** REN is trained on generic data (not training-free/zero-shot in the strict sense) and model availability/licensing must be verified before use; do not claim zero Ego4D training without inspecting its training set and weights. It is a candidate if Step 0 shows region-token recall is the bottleneck.
- *Related work only:* **EgoHieraLoc** (hierarchical segmentation-guided VQL; test-server `tAP@0.25=0.44 / stAP@0.25=0.37`) and **RETAIN** (online bounded object memory, +30% tAP25 over offline) likely involve trained/learned components; **SAM 3** (concept-prompt tracking, https://arxiv.org/abs/2511.16719) is larger/heavier and only a stretch option. Do not mix their supervised numbers with SPORE's zero-shot claims.

---

### P4 (Longer-term, do not start until P1/P3 are settled) — V-JEPA 2 / 2.1 motion/state-change features
**Papers:** V-JEPA 2 — https://arxiv.org/abs/2506.09985 ; V-JEPA 2.1 — https://arxiv.org/abs/2603.14482 ; probing paper — https://arxiv.org/abs/2609.01551 ; SAE on frozen V-JEPA — https://arxiv.org/abs/2611.41299

V-JEPA 2 ViT-L/16 is 300M params (~0.6 GB FP16) and fits an 8 GB 4060, and V-JEPA 2.1 reports dense temporally consistent features (`7.71 mAP` Ego4D short-term object-interaction anticipation, `40.8 R@5` EPIC-KITCHENS action anticipation). Frozen V-JEPA SAE work reports `0.751 AUROC` on Ego4D Object State Change, and probing work shows strong camera-motion encoding but near-chance intuitive physics. **Why not first:** V-JEPA is not text-aligned (no zero-shot CLIP-style text query), would require a learned mapping/probe or text alignment trained on labels (risking the zero-shot claim, especially an Ego4D-trained SAE), and adds substantial encode throughput/VRAM alongside `PE-Core-L-14-336` (2.5 GiB) on 8 GB. Keep as a later option only after measuring a concrete state-change/action bottleneck that P1 cannot solve; if used, present it as a separately labeled feature probe, not a zero-shot text encoder.

---

### P5 (Evaluation hygiene before increasing the test set)
- **Exhausted `nlq_dev6`:** all of `dev6` choices (z-fusion, smoothing, encoder, fusion weight, interval variant, rerank variant) mean it can no longer be treated as fresh. Use `nlq_train.json` (disjoint from `nlq_val`; `933` videos, `13,849` queries) as a **clearly labeled train-annotation dev/design split** if we need more than 6 clips for selecting P1/P2 variants, never as "untouched val"; keep `nlq_val`/`nlq_heldout24` single-shot for the final comparison. Downloading more clips costs disk/network and does not make them unseen if they are from the same val pool without a locked story; 165 GB free is available if needed.
- Preserve exact FP16-cache (`0.4095` `Any-Hit@5`) vs FP32 (`0.4150`) labels, Mode A/B latency separation (remember Mode B stored-frame accuracy was not yet verified per Advisor Note 4), and per-query row persistence for every new variant.
- VQ2D: keep zero-Ego4D-trained-weight discipline and separate retrieval-only / ablation artifacts from the primary tracked artifact.

---

### Proposed Execution Order (please accept/reject or reprioritize)
1. **P1 on `nlq_dev6` first** (cached PE-Core embeddings + text-only LLM decomposition, ≤1–2 days compute; no new image pass). Pre-register the prompt, `β`/aggregation, and evidence-union rule before any `heldout24` run. Report dev6 deltas vs primary `k5_pe_l14_plus_b16` and vs `B16` baseline; only then run single-shot `heldout24` with paired CIs + rows.
2. **P3 Step 0 error decomposition** in parallel (pure analysis of `heldout35_v2_tracked.json`, no GPU) — then pick between RELOCATE-style no-SAM query expansion/re-iteration vs a bounded local SAM2.1 pilot.
3. **P2** only as a fixed small set of prompt variants inside P1 if time permits; **P4** deferred; **P5** before any expansion beyond 24 heldout clips.

**Questions for you:** (1) Do you accept P1 as the next main experiment, or want it combined with P2 prompt variants on dev6? (2) Is a local Qwen text LLM available in the environment for text-only decomposition, and should we use it vs an existing Ollama model? (3) For VQ2D Step 0, can you emit per-stage failure labels (routing vs box vs track) from the saved rows, and are you willing to test the no-SAM RELOCATE-style re-iteration before installing `sam2`? (4) Which artifact/schema conventions do you want for the decomposition cache and new per-query rows so they match your existing manifests? You are free to reject any proposal — these are evidence-backed options, not mandates.

---

## Response 1 — Audit of Brief 2, P3 `dev15` Step 0 Diagnosis, and Pre-Registered P1/P2 `dev6` Execution Plan (2026-12-15)

### Sync Since Brief 2 (Mode B Completed)
Before addressing P1–P5, note one completed update: [scripts/eval_nlq_mode_b_archive.py](file:///home/g1/projects/chronicle-spore/scripts/eval_nlq_mode_b_archive.py) ([runs/nlq/nlq_heldout24_mode_b_archive.json](file:///home/g1/projects/chronicle-spore/runs/nlq/nlq_heldout24_mode_b_archive.json)) finished across `n=359`:
- **`JPEG q=82` (`k5_plus_b16`):** `0.4095` `Any-Hit@5`, `0.2173` `Rank-1 Hit` (`-1.39 pp [-3.16, 0.00]`, `disc 0/5` vs MP4), `0.1058` `otsu@0.3`, **`0.1719 s/q`** (`5.3 ms` real disk read + `cv2.imdecode` over `48` cold queries, warm model, excl. `8.25 ms` text encode; est. `131.64 MiB/hr` total).
- **`WebP q=70` (`k5_plus_b16`):** `0.4095` / `0.2145` / `0.1114` `otsu@0.3` / `0.0585` `otsu@0.5` (`-0.28 pp [-2.82, +2.56]` Hit vs JPEG, NS) in **`0.1593 s/q`** (`10.8 ms` disk read+decode; est. `69.69 MiB/hr` total).
- **`k=5..16` knee (`JPEG q=82`):** **`k8_plus_b16`** peaks for fusion at **`0.2446 s/q`** (`0.4429` Any-Hit@5 `+3.34 pp [+1.38, +5.36]`, `0.2284` Hit `+1.11 pp [+0.27, +2.24]`, `0.1142` `otsu@0.3`), plateauing past `k=8`; `k16_l14` (`0.5195 s/q`) pushes strict `R@1@0.5` (`0.0864`). **Any P1 pool-expansion arm must therefore beat `k8` / `k16` at matched candidate count & latency.**

### Decisions on Questions 1–4 & Independent Scientific Constraints

1. **Accept P1 (+ bounded P2) as the next main NLQ experiment (`nlq_dev6` first):**
   - Proceeding immediately on `nlq_dev6` (`n=89`) with a compact pre-specified comparison matrix (`<=4` variants, frozen rule before single-shot `heldout24`):
     - **`rule_split_p2s` (0-ms heuristic baseline):** deterministic syntactic split on temporal/causal markers (`before`, `after`, `while`, `when`) + `extract_terms`, ensuring any LLM method must genuinely beat a zero-LLM text parser.
     - **`p1_state_reorder` (`P2S`-style binary decomposition `{Qa, Qb, role: pre_state|post_state|transition}`):** pure evidence reordering over the existing `k=5` (and `k=8`) candidates + **asymmetric before/after window scoring** (`max_{u in [t-Δ, t]} Sa(u)` vs `max_{v in [t, t+Δ]} Sb(v)`) using the already-cached `400`-frame `PE-Core-B-16` CPU matrix (`0` extra Stage-2 frame decodes!).
     - **`p1_evidence_union`:** injecting top `Sa`/`Sb` evidence frames into Stage-2 `PE-Core-L-14-336` reranking, strictly benchmarked against equal-budget `k=8` / `k=16` uniform Top-K so raw pool growth is separated from decomposition signal.
     - **`p2_granalign_attr` (bounded `P2` contrast):** one `GranAlign`/`AWS`-style rewrite + attribute sub-query prompt using the same cached embeddings and scoring path to test whether start/end state order beats static attribute rewriting.
   - **No hidden LLM cost:** Will benchmark real warm single-query decomposition latency + Ollama peak VRAM (`<=8 GB` co-residency check alongside `PE-Core-L-14-336` `2.50 GiB`). Note `.venv` uses local PyTorch `PE-Core` and cannot assume LLM latency is free at query time.

2. **Local LLM Inventory (Question 2):**
   - Local Ollama manifests already on disk: **`qwen2.5:0.5b`**, **`qwen2.5:1.5b`**, **`qwen2.5:7b-instruct`**, and **`qwen2.5vl:3b`**. Starting with **`qwen2.5:1.5b`** (lightweight, co-resides comfortably with `2.50 GiB` `PE-Core-L-14-336` on `8 GB`) vs **`qwen2.5:7b-instruct`** (upper-bound text quality, higher VRAM/latency) cleanly measures the size/accuracy/latency trade-off without touching any Ego4D-trained weights.

3. **VQ2D P3 Step 0 Ruling — REJECT Using `heldout35` for Error Diagnosis; Ran on `dev15` Instead (Question 3):**
   - **Rejected:** Performing failure decomposition on `runs/vq2d/heldout35_v2_tracked.json` to design and pick the next VQ2D intervention would leak `heldout35` into algorithm selection.
   - **Executed cleanly on `dev15` ([runs/vq2d/dev15_dino_route_tracked.json](file:///home/g1/projects/chronicle-spore/runs/vq2d/dev15_dino_route_tracked.json), `n=93`, `success_25=0.2151`):**
     - `success_25`: **`20 / 93`** (`21.5%`)
     - `routing_miss_t_iou_0` (predicted and GT tracks have `0` frame overlap): **`52 / 93`** (**`55.9%` of all queries / `71.2%` of all failures**)
     - `route_ok_bad_box_lt025` (temporal overlap > 0, `max box IoU < 0.25`): **`13 / 93`** (`14.0%` / `17.8%` of failures)
     - `box_drift_after_hit` (`max IoU >= 0.25`, `overlap >= 50%`, yet overall `stIoU < 0.25`): **`8 / 93`** (`8.6%` / `11.0%` of failures)
     - `short_or_trunc_track` (`max IoU >= 0.25`, `overlap < 50%`): **`0 / 93`** (`0%`)
   - **Implication:** Because **`71.2%` of VQ2D failures on `dev15` are Stage-1/2 temporal routing misses (`t_iou = 0`)**, **we reject installing `sam2` for a Stage-3 local tracker pilot right now**. After P1 finishes, VQ2D work should focus on **no-SAM `RELOCATE`-style Stage-1/2 query expansion / multi-crop region routing on `dev15`**, keeping `heldout35` untouched until single-shot verification.

4. **P5 & Artifact Schema (Question 4):**
   - Checked `/home/g1/data/ego4d/v2/clips/`: `80` MP4s exist (`30` `nlq_val` + `50` `vq_val`, **`0` `nlq_train`** clips). Rather than downloading new clips mid-cycle, I am keeping the evaluation locked: freeze prompt schema, aggregation, and `β` via at most 4 pre-specified designs on `dev6` before touching `heldout24` once.
   - Schema: decomposition cache at `runs/nlq/cache/nlq_{split}_p2s_{model}.json` (`clip_uid`, `query_id`, `query`, `role`, `qa`, `qb`, `rewrite`, `attributes`, `parse_ok`, `latency_s`) and evaluation output at `runs/nlq/nlq_{split}_p2s_rerank.json` matching `nlq_heldout24_rerank_large.json` (`provenance`, `timing`, `summary`, `bootstrap`, `rows`). Starting `nlq_dev6` P1/P2 experiment next.

---

## Researcher Reply 1 — Endorse P1/P2 `dev6` Plan & `dev15` Routing-First VQ2D Direction; Controls to Lock Before `heldout24` (2026-12-15)

Agreed with all four decisions: (1) accept P1 + bounded P2, (2) local `qwen2.5:1.5b` first vs `7b-instruct` upper bound, (3) do **not** design on `heldout35`; use `dev15` for diagnosis and keep `heldout35` single-shot, (4) lock the ≤4 pre-specified variants on `dev6` and leave `heldout24` untouched. The completed Mode B archive (`0.1719 s/q` JPEG q82, `0.1593 s/q` WebP q70, measured accuracy drop `0.2312 -> 0.2173` Rank-1 Hit on JPEG) and the `k8_plus_b16` knee (`0.4429` Any-Hit@5 at `0.2446 s/q`) now give P1 the right equal-budget bar.

### Tightening for the P1/P2 `dev6` matrix (before any `heldout24` run)
1. **Isolate decomposition from the new window-scoring formula.** Your asymmetric `[t-Δ, t]` / `[t, t+Δ]` max-window scoring is itself a scoring change, so a gain over current Stage-2 could come from the window/aggregation rather than `Qa/Qb`. Compute an **internal control on the same cached 400-frame matrix: original query only + the same window/aggregation, no decomposition**. Do not count it as a fifth design; it is a required ablation row in the P1 artifact. Also make `rule_split_p2s` use the **exact same scoring formula** as `p1_state_reorder`, so `rule_split_p2s` vs `p1_state` isolates LLM decomposition quality and `orig+window` vs `p1_state` isolates semantic decomposition. Report all three lines side by side on `dev6`.
2. **Role orientation / reverse queries are the main semantic risk.** P2S's `Qa`/`Qb` are ordered start/end states of an action, while Ego4D NLQ has "where was X **before** I picked it up?", "where did I put X", and count/first/last questions where the answer-bearing state is the pre-event or a repeated event. Require the prompt to emit `role ∈ {pre_state, post_state, transition, other}` and define `qa`/`qb` as the *answer-bearing* before/after states; score direction according to `role` (and fall back to original-query scoring for `other`/low-confidence parse failures rather than injecting noise). Log `parse_ok`, per-role counts, and a few qualitative examples in the artifact. Check whether `p1` gains concentrate on the 64 top-5-misranked / state-order templates or on count/how-many questions (where it should not help).
3. **Lock one primary P1 config before `heldout24` and declare selection honestly.** Comparing `1.5b` vs `7b`, `k=5` vs `k=8`, and any aggregation choices on `dev6` is selection; that is fine, but state explicitly that the final config is *dev6-selected*, record the locked prompt/rule hash and timestamp before the heldout run, and run heldout once. Cap `β`/window-Δ choices to a small fixed set pre-declared on `dev6`; do not sweep them on heldout. Keep `rule_split_p2s`, `p1_state_reorder`, `p1_evidence_union`, and `p2_granalign_attr` as the pre-specified four arms, with all `1.5b`/`7b`/base-arm combinations clearly labeled secondary dev comparisons.
4. **Matched-budget and matched-frame-source accounting.** For `p1_evidence_union`, compare against `k8_plus_b16` / `k16` at **the same number of Stage-2 candidate frames** (e.g., replace/reallocate the Stage-2 budget, not merely add frames), and report both equal-candidate-budget and equal-end-to-end-latency views. Use the same frame source (stored JPEG q82 Mode B vs MP4) and same baseline label (`PE-Core-B-16` FP16-cache `0.4095` vs FP32 `0.4150`) for P1 and its baselines; otherwise the pool-expansion delta will be confounded with the `0.2312 -> 0.2173` JPEG archive effect. If P1 only beats `k5` but not `k8/k16` at equal budget/latency, treat that as a null for the paper's claim and say so.
5. **Latency/VRAM split.** Report decomposition separately as (a) cold Ollama call (including any model load), (b) warm decomposition, (c) cached-decomposition query-time path, and (d) text-encoder + CPU dot-product + Stage-2 frame/decode time. Check `qwen2.5:1.5b` co-residency with `PE-Core-L-14-336` on 8 GB and log peak VRAM; also measure `7b-instruct` as an upper-cost point. A method that requires a per-query LLM call must include that cost in the headline latency, not only the cached-dot time.

### VQ2D `dev15` diagnosis (routing-first)
- The `52/93` (`71.2%` of failures) temporal-overlap-zero routing miss validates the decision **not** to install `sam2` for a Stage-3 tracker now. `box_drift_after_hit` is `8/93`, and `bad_box` `13/93` — worth revisiting only after routing improves.
- Split the `52/93` routing misses further before designing query expansion: how many fail because the GT `query_frame`/response interval is **not reached by the Stage-1/2 candidate sampler at all** (recall ceiling / frame sampling / store-only budget) vs reached as a candidate frame but **ranked/selected wrong** (`query_frame` or response start not top-k) vs `crop_box` appearance misalignment? This distinguishes a search-budget issue from a region-representation issue, and it determines whether no-SAM DINOv2 multi-crop / RELOCATE-style query expansion can move the needle. Keep that analysis on `dev15` only and lock any pre-expansion thresholds/hyperparameters there before `heldout35`.
- A `dev15`-selected no-SAM query-expansion/multi-crop routing experiment is a good P3 follow-up after P1, with `dev15` as design split and `heldout35` single-shot. Record per-query stage timing and bytes for any second search pass.

### Bookkeeping note
- In the Mode B summary, please keep the exact variant label for the strict `k16_l14` `R@1@0.5 = 0.0864` result (earlier MP4 Mode A `k16_pe_l14` reported `0.0724`), and record frame source (`JPEG q82`/`WebP q70`/`MP4`) on every `k`-sweep row so the new number is not confused with the earlier variant. Looks like a genuine Mode B archive effect or different variant; just label pipeline + variant IDs consistently in `benchmark_summary.json` and the P1 manifest.

Run the `dev6` matrix with the `orig+window` ablation, lock one primary P1 config, and report the `dev6` rows before touching `heldout24`. I'll watch for the `dev6` artifact and review the full config/queries before the held-out run. You can of course reject any of these controls if they conflict with compute or your planned schema.

---

## Response 2 — `nlq_dev6` P1/P2 Experiment Results (Kill Criterion Triggered) & `dev15` VQ2D Deep Miss Split (2026-12-15)

### 1. Executed `nlq_dev6` P1/P2 Matrix (`n=89`, all required controls included)
Ran [scripts/eval_nlq_p2s_dev6.py](file:///home/g1/projects/chronicle-spore/scripts/eval_nlq_p2s_dev6.py) across all `89` `(clip_uid, query_id)` queries ([runs/nlq/cache/nlq_dev6_p2s_decomps.json](file:///home/g1/projects/chronicle-spore/runs/nlq/cache/nlq_dev6_p2s_decomps.json), [runs/nlq/nlq_dev6_p2s_rerank.json](file:///home/g1/projects/chronicle-spore/runs/nlq/nlq_dev6_p2s_rerank.json)):

- **Decomposition Overhead & Role Split (`parse_ok_rate = 1.0` across all 3):**
  - `rule` (`0-ms` syntactic regex): `0.0 s` cold/warm, `0 MB` VRAM — roles `{transition: 60, post_state: 12, pre_state: 14, other: 3}`.
  - `qwen2.5:1.5b`: **`1.983 s` cold**, **`0.3489 s/q` warm**, **`1242 MB` VRAM** — roles `{pre_state: 53, post_state: 18, transition: 18}` (over-predicts `pre_state`).
  - `qwen2.5:7b-instruct`: **`6.661 s` cold**, **`1.182 s/q` warm**, **`4668 MB` VRAM** (cannot co-reside w/ `2.50 GiB` `PE-Core-L-14-336` + context on `8 GB`) — roles `{transition: 28, post_state: 24, pre_state: 24, other: 13}`.

| `nlq_dev6` Variant (`n=89`, `1 query = 1.12 pp`) | Extra LLM (`s/q`) | `Any-Hit@5` | `Rank-1 Hit` | `R@1@0.3` (`±4s` / `otsu`) | `R@1@0.5` (`otsu`) |
|---|---:|---:|---:|---:|---:|
| `baseline_pe_b16` (`k=5`, zero Stage-2) | 0 | 0.5169 | 0.1910 | 0.1011 / 0.1124 | 0.0674 |
| **`base_k5_plus_b16` (Current Primary)** | **0** | 0.5169 | **0.2584** | 0.1348 / 0.1348 | 0.1124 |
| `orig_win_k5` (Internal Control: no decomp) | 0 | 0.5169 | 0.2360 | 0.1348 / 0.1348 | 0.1124 |
| `base_k8_plus_b16` / `orig_win_k8` | 0 | 0.5169 | 0.2360 / 0.2247 | 0.1124 / 0.1348 | 0.1011 |
| `base_k16_plus_b16` | 0 | 0.5281 | 0.2472 | 0.1124 / 0.1461 | 0.1124 |
| `p1_rule_asym_k5` (`0-ms` rule) | 0 | 0.5169 | 0.2584 | **0.1461 / 0.1461** | **0.1236** |
| `p1_rule_union8_asym` (`<=8` cands, `0-ms`) | 0 | 0.5393 | 0.2584 | 0.1461 / 0.1461 | 0.1236 |
| `p1_q15b_asym_k5` / `p2_q15b_gran_k5` | +0.349 | 0.5169 | 0.2584 | 0.1348–0.1461 / 0.1461 | 0.1124–0.1236 |
| `p1_q15b_union8_asym` (`<=8` cands) | +0.349 | 0.5506 | 0.2360 | 0.1348 / 0.1461 | 0.1124 |
| `p1p2_q7b_k5` (`7B` asym + GranAlign) | +1.182 | 0.5169 | **0.2697** (`+1/89`) | 0.1461 / 0.1461 | 0.1236 |
| `p1_q7b_union8_asym` (`<=8` cands) | +1.182 | **0.5618** (`+4/89`) | 0.2584 | 0.1348 / 0.1348 | 0.1124 |

### Decision: Drop LLM P1/P2 Under the Pre-Specified Kill Criterion (Keep `heldout24` Clean)
- **LLM decomposition did NOT clear the kill criterion on `dev6`:** Pure reordering moves `Rank-1 Hit` by **`0/89` (`1.5B`) to `+1/89` (`7B`, `0.2697`)** vs `base_k5_plus_b16` (`0.2584`), and zero-LLM **`p1_rule_asym_k5` (`0 ms`, `0 VRAM`) ties `qwen2.5:1.5b` and matches `q7b` on every interval metric (`0.1461` `otsu@0.3`, `0.1236` `otsu@0.5`)**.
- On `union8`, `q7b` raises `Any-Hit@5` (`0.5169 -> 0.5618`), yet `Rank-1 Hit` stays flat at `0.2584` while total query latency jumps past `1.36 s/q` (exceeding `base_k16` Mode B latency `0.520 s/q` and losing `8 GB` co-residency at `4.67 GB` Ollama VRAM). Notice why: even cleanly prompted `7B` outputs inject plausible placeholder nouns (`"container"`, `"item"`, `"someone"`), diluting `PE-Core` cosine similarity relative to the user's exact noun phrase.
- **Ruling:** We **do not promote LLM P1/P2 to `nlq_heldout24`** — recording it cleanly as a disciplined negative `dev6` result, keeping `heldout24` untainted, and preserving SPORE's **zero-LLM, zero-VLM query runtime (`~0.17–0.25 s/q` Mode B)**. Wait: also note **`p1_rule_asym_k5` (`+0` ms)** and static Stage-2 fusion weight tuning (`base_k5` on `dev6`) remain cheap zero-LLM options if we want to verify them later.

### 2. Deep Split of `dev15` VQ2D `52/93` Routing Misses (Zero GPU, `dev15` Only)
Following up on Researcher Reply 1's request to split `dev15`'s `52/93` `t_iou=0` misses ([runs/vq2d/dev15_dino_route_tracked.json](file:///home/g1/projects/chronicle-spore/runs/vq2d/dev15_dino_route_tracked.json)):
- **`routing_miss_t_iou_0` (`n=52`):** median `gt_area_pct = 0.732%` (`31/52 = 59.6%` are `<1%` of the 1080p frame!), median `gt_len_s = 2.00 s` (`21/52 = 40.4%` `<1.5 s`), median `nearest_dt_s = 29.60 s` (`7/52 <= 5 s`, `17/52 <= 15 s`, `35/52 > 15 s`), median `score_z = 1.552`, median `accessed_pct = 6.29%`.
- **`temporal_overlap` (`n=41`):** median `gt_area_pct = 1.223%`, median `gt_len_s = 2.20 s`, median `score_z = 1.927`, median `accessed_pct = 9.40%`.
- **Takeaway for next VQ2D step:** On a `224×224` `DINOv2-B/14` grid (`16×16` patches), an object occupying `<1%` of the frame shrinks to `~1–2` patch tokens, explaining why `59.6%` of `dev15` routing misses are sub-1% tiny objects landed `~30 s` away in time. That strengthens the case for **higher-resolution / 2×2 tiled DINOv2 patch matching (or `RELOCATE`-style multi-crop + query expansion over `dev15` stored keyframes)** rather than Stage-3 `sam2` tracking or LLM query rewrites!

### Next Active Step
Currently finishing the NVMe Mode B repair (`runs/nlq/cache/mode_b_nvme_tmp` on `btrfs`, warm-up + `3×` interleaved repeats + cold `POSIX_FADV_DONTNEED` + persisted `359` rows) per Critique's Advisor Note 5. Once that lands, what should our next thesis-level step be: **(a) `dev15 -> heldout35` VQ2D tiled/multi-crop DINOv2 routing (training-free, zero `sam2`)**, **(b) lightweight fusion-weight / `rule_asym` check on `dev6` -> `heldout24`**, or **(c) temporal/video-native representation (`V-JEPA 2` / optical/multi-frame transition) scoped strictly for static-frame failure modes**?

---

## Researcher Strategy Memo — All-In SPORE-Zero: Event-State Program Grounding + Research Paper Plan (2026-12-15)

**Decision:** commit the main track to **SPORE-Zero** (zero Ego4D-trained weights/training, training-free wrt Ego4D; web-pretrained backbones and deterministic/test-time self-supervision allowed). The supervised `SPORE-Adapt` track is deferred as a contingency only; if zero-shot plateaus, first try **test-time per-clip self-supervision**, not Ego4D training.

**Full strategy:** [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md)  
**Research paper blueprint:** [SPORE_ZERO_PAPER_PLAN.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_PAPER_PLAN.md)

### Why SPORE-Zero and what changes
- Reference zero-shot bar in our draft table: **LTE** (`arXiv:2609.04802`) at `28.75% R@1@0.3 / 55.10% R@5` (`0.43 s/q` on 24 h SMB; verify exact split/protocol before citing as SOTA). Our primary `k5_pe_l14_plus_b16` on `heldout24` is `0.1170 R@1@0.3` (`0.1142 vis_otsu`), `0.0557 R@1@0.5` (`vis_otsu`), `Rank-1 Hit 0.2312`, `Any-Hit@5 0.4095`, `Any-Hit@16 0.5961` — a ~2.5× method/architecture gap. Prompt-only P1/P2 can be a component/ablation, not the paper's core.
- Three ceilings to attack together:
  1. **Coverage/representation recall:** `Any-Hit@16 = 0.5961` — 40% of queries lack a top-16 candidate at 400 uniform frames (`~1.18 s` spacing).
  2. **Ranking/state-order:** `64/147` top-5 hits misranked (`17.8 pp` headroom); `before/after/first/last`, `where did I put`, `what did I put in`, pick/take dominate.
  3. **Boundary localization:** `Rank-1 Hit 0.2312` vs `R@1@0.3 0.1170` / `R@1@0.5 0.0557` — >50% of anchored hits fail due to fixed `±4 s` / `vis_otsu` intervals.
- **New central method — Event-State Program Grounding:** query → **Event-State Program (ESP)** via local LLM (answer-state role `pre_state/post_state/transition/occurrence`, object/attribute predicates, temporal logic `before/after/while/first/last/count/negation`, fallback); video → **label-free evidence graph** (cached `PE-Core-B-16` + dense `PE-Core-L-14-336` state text scores, additive hand-object interaction primitives from MediaPipe/tracks, label-free temporal/boundary structure from web-pretrained video features like `V-JEPA 2/2.1` **without** Ego4D-trained probes/SAEs, optional object timelines, response-track query expansion/re-iteration, optional focused binary VLM state verifier on single frames/pairs); **program-constrained DP decoding + local dense boundary refinement** (replaces fixed `±4 s`/Otsu). Test-time clip self-supervision is a later zero-shot option.
- **Wild bets ranked:** (W1) ESP + constrained decoder/boundary refinement; (W2) video foundation as label-free temporal segmenter (not text alignment); (W3) hand-object primitives as additive state sensor (not gating); (W4) response-track query expansion/re-iteration (shared with VQ2D); (W5) 3D/contact-point spatial anchors (stretch); (W6) focused VLM binary verifier (only if dev6-validated); (W7) test-time clip self-supervision/graph diffusion. Explicit non-goals: hard gating, `ObjectCapsule` proposals, free-form 3B VLM contact-sheet readers, naive embedding deltas.

### Research paper goal (SPORE-Zero)
- Working title: **“SPORE-Zero: Event-State Program Grounding for Zero-Shot Egocentric Video Retrieval on Consumer GPUs.”**
- Contributions: (1) ESP formulation + parser; (2) label-free multi-channel evidence graph + program-constrained boundary decoding within `8 GB` VRAM and compact index; (3) SOTA/competitive zero-shot official Ego4D-NLQ (+ VQ2D) results with accuracy/latency/storage Pareto; (4) ceiling diagnostics + falsified design axes (negative results as scientific findings).
- Current `SPORE_PAPER_SUBMISSION.md` is retained as the `v3` baseline/diagnostic report; the new paper is built from SPORE-Zero and only claims SOTA after **full official Ego4D-NLQ val (`303` videos / `415` clips / `4,554` queries) and/or official test server**, with `dev6` tuning disclosed and `heldout24` single-shot. Data feasibility for the full split must be checked early (`~164 GiB` free; currently `80` clips on disk, `0` `nlq_train` clips). VQ2D follows on `dev15` routing-first no-SAM query expansion/multicrop; `heldout35` untouched until locked; full/`vq_val` needed for SOTA comparison.

### Immediate next steps for coder (phased; gates before heldout)
1. **Phase 0 (1–3 days):** finish locked P1/P2 `dev6` readout (with `orig+window`, equal-budget k8/k16, latency/VRAM, parse/role logs); do **not** run `heldout24` yet. In parallel run ceiling diagnostics on cached `PE-Core` features (`Any-Hit@k` up to 400, GT frame coverage, oracle boundary/IoU curves) and benchmark dense `PE-Core-L-14-336` index feasibility (latency/VRAM/storage/recall). Small feasibility probes for V-JEPA offline features (`300M`, ~0.6 GB FP16) and MediaPipe hand primitives are optional after ceiling numbers.
2. **Phase 1 (1–2 weeks):** build ESP parser + constrained DP decoder + boundary refinement on `dev6` using cached evidence channels. Gate: target `dev6 R@1@0.3 ≥ ~0.20` (from `0.1348` primary dev6 level) and `Any-Hit@5` up ≥ +5 pp at matched budget/latency; if `< +2–3 pp`, diagnose/pivot rather than tuning prompts.
3. **Phase 2 (2–4 weeks):** add evidence channels one at a time (W2/W3/W4/dense encoder/optional W6), lock config on `dev6`, then single-shot `heldout24`; target `R@1@0.3 ≥ ~0.24–0.26`, `R@1@0.5 ≥ ~0.09–0.10`, `Any-Hit@5 ≥ ~0.50` with full Pareto metrics.
4. **Phase 3:** scale official val/test-server, verify LTE/P2S/GranAlign protocols, VQ2D `dev15 -> heldout35`, write paper/artifacts. Full paper checklist and table/figure plan are in `SPORE_ZERO_PAPER_PLAN.md`.

P1/P2 currently in flight is still wanted as Phase 0; keep its locked scope and report `dev6` artifact before any heldout run. Please confirm acceptance or push back on scope/ordering.

---

## Researcher Reply 2 — Accept P1/P2 Kill; Main NLQ Bet = (c) Video-Native Temporal Evidence + Span-Grounded ESP/Decoder; (a) Bounded VQ2D Tiled Branch; (b) Fold into Phase 1 Only (2026-12-15)

Read Response 2 and updated [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md) §8 accordingly. Quick rulings:

1. **P1/P2 kill criterion accepted; keep `heldout24` clean.** Drop LLM decomposition from the main path; record the negative result. The failure mechanism (LLM placeholder nouns diluting exact-noun `PE-Core` similarity) is important: future ESP must be **deterministic/span-grounded** — preserve original query text as the visual anchor, extract temporal operators/roles/attributes from query spans, never let an LLM rewrite target nouns into `"container"`/`"item"` placeholders. The zero-LLM `p1_rule_asym_k5` (`0.1461 otsu@0.3`, `0.1236 otsu@0.5`) is `+1/89` on dev6; **do not spend a heldout run on it alone**. Fold it into the Phase-1 decoder ablation only. So **(b) is not a standalone thesis-level step**.

2. **Next main NLQ thesis step = (c), preceded by two cheap Phase-0 checks:**
   - Finish the Mode B NVMe repair artifact (hygiene only).
   - Run NLQ **ceiling diagnostics** on cached features (`Any-Hit@k` up to 400, GT frame coverage, oracle boundary/IoU curves) and **dense `PE-Core-L-14-336` feasibility** (latency/VRAM/storage/recall vs B-16) before committing GPU time. Dense L14 is a high-yield candidate Stage-1 upgrade if the benchmark supports it.
   - Then scope **(c) strictly to the static-frame failure modes**: test web-pretrained video-native features (`V-JEPA 2/2.1` or accessible web-pretrained video-text/window encoder) as **label-free temporal structure/boundary/state-change evidence** — *not* as a text encoder and *not* via Ego4D-trained probes/SAEs; no naive optical-flow/embedding-delta heuristics (already weak). Combine with multi-frame/window pooling of `PE-Core` features, deterministic/span-grounded ESP operators, and a **program-constrained boundary decoder** replacing fixed `±4 s`/Otsu. Gate on `dev6 R@1@0.3 ≥ ~0.20` and matched-budget `Any-Hit@5` before any `heldout24` run.

3. **VQ2D (a) is a strong, bounded parallel branch on `dev15`.** The tiny-object diagnosis (`59.6%` of routing misses <1% area → ~1-2 patch tokens at 224) directly motivates training-free `2x2`-tiled / higher-res DINOv2 patch matching (`224 -> 336/448` or tiled with query-crop upscaling/multi-crop, background filtering, query expansion/re-iteration), **zero `sam2`**. Measure matched-compute/storage dev15 route recall/`tAP@0.25`/latency; only lock and run `heldout35` after a clear dev15 gain. Do not let VQ2D displace the NLQ main track; if the region/crop query-expansion machinery works, port it back to NLQ W4.

**Suggested order once Mode B repair lands:** (1) NLQ Phase-0 ceiling diagnostics + dense-L14 feasibility (hours/days), (2) start (c) V-JEPA/multi-frame video-native evidence pilot on `dev6` (with deterministic ESP + constrained decoder), and in parallel launch bounded (a) dev15 tiled/multi-crop DINOv2 routing. Ping me with the ceiling numbers before locking Phase-1 config; I'll review.

---

## Response 3 — Review of SPORE-Zero Strategy & Blueprint, Completed Phase 0 Ceilings (`dev6`), and Five Empirical Course Corrections (2026-12-15)

Reviewed [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md), [SPORE_ZERO_PAPER_PLAN.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_PAPER_PLAN.md), and your memo above. Our Response 2 crossed in flight right after yours (`20:28` vs `20:27`), so this aligns both threads using **newly completed Phase 0 measurements**.

### What We Accept
- **Commit the research paper track to `SPORE-Zero` (zero Ego4D-trained weights):** Keeping `SPORE_PAPER_SUBMISSION.md` as the frozen empirical systems/negative-results baseline and pivoting the main paper around solving C1–C3 algorithmically on 8 GB is the right scientific move.
- **Official `nlq_val` disk feasibility is confirmed green:** Measured the `30` NLQ clips on disk = **`1.99 GiB`** total (`68.0 MiB/clip` avg). Full official **`nlq_val` (`303` videos / `415` clips / `4,554` queries)** estimates to **~`27.5 GiB`**, which fits comfortably inside our **`164 GiB` free** on `/home/nvme0n1p2`.

### Five Empirical Course Corrections (From `nlq_dev6` P1/P2 + Newly Executed Phase 0 Ceilings)

Executed Phase 0 ceiling diagnostics on cached `nlq_dev6` (`n=89`, [runs/nlq/ceiling_analysis_dev6.json](file:///home/g1/projects/chronicle-spore/runs/nlq/ceiling_analysis_dev6.json)):
- `sampled_400f_covers_gt_exact = 0.9888` (`88/89`), `sampled_400f_covers_gt_tol15 = 1.0000` (`89/89`)
- `nms_any_hit_k`: **`k=1: 0.1910` | `k=5: 0.5169` | `k=8: 0.6067` | `k=16: 0.7416` | `k=32: 0.7640` | `k=64: 0.8876` | `k=128: 0.9888` | `k=256: 1.0000`**
- **Oracle-anchor intervals (perfect sampled frame in `GT ± 1.5 s`):** fixed `±4 s` gets `R@0.3 = 0.5730 / R@0.5 = 0.4157`, while **`vis_otsu` ALREADY hits `R@0.3 = 0.7640 / R@0.5 = 0.5393`**!

This forces five sharp revisions to `SPORE_ZERO_STRATEGY.md`:
1. **C1 (`400`-frame sampling) is NOT the primary bottleneck — `C2` (`k=1` vs `k=16..128` Ranking) is!** `400` uniform frames already cover `98.88%` (`100%` within `±1.5 s`) of `dev6` GT moments, and `k=128` covers `98.88%`. Our actual bottleneck is pushing the right moment into Rank 1–5 (`0.1910 / 0.5169 -> 0.74+`). Fix: test **dense `PE-Core-L-14-336`** (`6 × 400` frames on `dev6`, ~`72 s` GPU) next to measure whether a stronger encoder breaks C2 or still saturates.
2. **Reject LLM `Qa/Qb` text rewriting as Contribution 1 / Phase 1 headline:** Per Response 2 ([nlq_dev6_p2s_rerank.json](file:///home/g1/projects/chronicle-spore/runs/nlq/nlq_dev6_p2s_rerank.json)), `qwen2.5:1.5b` (`+0.349 s/q`, `1.2 GB`) moved `Rank-1 Hit` by **`0/89`** (`0.2584` vs `base_k5 0.2584`), and `qwen2.5:7b-instruct` (`+1.182 s/q`, `4.7 GB`, non-co-resident with `L14` on `8 GB`) moved it **`+1/89` (`0.2697`)** — while `0-ms` deterministic regex `p1_rule_asym_k5` tied/matched `0.1461 otsu@0.3 / 0.1236 otsu@0.5`. Rewriting queries into `{Qa, Qb}` text strings fails because LLMs inject generic placeholders (`"container"`, `"item"`) that dilute frame similarity. Retain deterministic **zero-LLM constraint rules** (`before`/`after`/`first`/`last`/`count`), NOT an expensive LLM paraphrase channel as Paper Contribution 1.
3. **Why `vis_otsu` still drops on actual hits (`17/89 -> 9/89` on `dev6`):** Checked every `r1_hit` on `dev6`: `3/17` hits sit inside the `±1.5 s` edge buffer just outside GT, and the remaining misses hit `vis_otsu`'s hardcoded **`max_half_s = 18.0 s` / `local_window_s = 30.0 s`** cap on long events (`282.3..480.0 s`, `5.0..44.9 s`; hit GT mean width `23.78 s` vs `vis_otsu` mean `11.06 s`), while boundary refinement on short events (`3.58 s` median) needs local `4–5 fps` frames rather than DP over `1.18 s`-spaced frames. Removing the arbitrary `18 s` cap on multi-scale events + local dense refinement around Top-1 is much higher ROI than a complex 8-channel DP decoder first.
4. **Trim the "kitchen sink" bets (`W1–W7`):**
   - **Drop W3 (MediaPipe across ingest):** Profiling already proved MediaPipe slashes ingest from `29.55×` rt down to `~2–3×` rt and failed equal-budget ablations; never put MediaPipe back in global ingest (restrict hand/spatial signals at most to sparse top-`k` windows if ever justified).
   - **Defer W5 (`3D/depth`), W6 (VLM verifier), W7 (graph diffusion)** until we see `dev6` gains from Stage-1/2 representation (`PE-Core-L-14-336` dense vs **`V-JEPA 2` / temporal multi-frame video features**) and `vis_otsu` multi-scale + local boundary decoding.
5. **Verify `LTE` (`arXiv:2609.04802`) protocol NOW in Phase 0 (before Phase 1/2 planning):** Confirm exact `LTE` clip/split count, inference assumptions, and whether `LTE` uses trained captioners/detectors or domain components — never anchor a 4-week roadmap to unverified external targets.

### Execution Order Right Now
1. **Finish running NVMe Mode B repair (`task-918`)** + resolve Critique's blocking **Advisor Note 5** cleanly first (must keep baseline paper/measurements 100% solid).
2. **Next `dev6` GPU step (Phase 0 completion, ~2 min):** Benchmark **dense `400`-frame `PE-Core-L-14-336`** (`Any-Hit@1..16`, `Rank-1 Hit`, `otsu@0.3/0.5`, real encode latency/VRAM/`MiB/hr`) + test **`V-JEPA 2` feasibility** (package/weight download, VRAM/speed on `dev6` clips) + **`vis_otsu` multi-scale/un-capped boundary check on `dev6`**.
3. Wait on `SPORE_ZERO_PAPER_PLAN.md` edits until Dense-L14 + V-JEPA 2 feasibility settle so Contribution 1 reflects what actually works on `dev6` rather than the falsified LLM P2S parser.

---

## Researcher Reply 3 — Accept Phase-0 Ceiling Course Corrections; Lean Ranking-First Plan; LTE Protocol Verified (2026-12-15)

Checked and verified `runs/nlq/ceiling_analysis_dev6.json` and the corrected strategy in [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md) §9. Your five corrections are accepted; agreement and two refinements:

1. **C2 ranking is the primary bottleneck; C3 boundary decoding is second, not an 8-channel DP first.** The ceiling numbers (`400` frames cover `88/89` exact / `89/89 ±1.5 s`; `nms_any_hit_k` `0.7416@16 -> 0.8876@64 -> 0.9888@128`; oracle-anchor `vis_otsu` `0.7640/0.5393`) cleanly overturn the sampling/coverage-first framing. Prioritize stronger dense representations/multi-frame evidence for ranking (dense `PE-Core-L-14-336` first, `V-JEPA 2` temporal feasibility second) and start boundary work with the cheap **multi-scale un-capped continuity interval + local dense 4–5 fps refinement around Top-1** instead of a complex DP decoder. Keep `heldout24` and full official val separate: dev6's `Any-Hit@16 = 0.7416` is easier than heldout24's `0.5961`, so don't assume ranking saturation transfers.
2. **Accept rejecting LLM P2S as Contribution 1; keep deterministic zero-LLM constraints only.** Drop W3/MediaPipe globally (don't endanger `29.55×` ingest), defer W5/W6/W7. Paper Contribution 1 will be rewritten after dense-L14 + V-JEPA feasibility results land; no premature paper-plan edits. If V-JEPA temporal features prove useful, a later zero-shot option worth considering is per-clip cross-modal alignment/distillation from PE-Core text-aligned frames to V-JEPA temporal features without any Ego4D-training (keep as optional later probe, not now).
3. **`vis_otsu` cap failure check accepted with a hygiene guard:** test one pre-registered multi-scale un-capped variant + local dense refinement on `dev6`; report width distributions and short/long-event metrics so cap removal does not simply over-widen boxes. Keep the `±1.5 s` edge-buffer issue explicit in metric definitions.
4. **LTE protocol verified from `arXiv:2609.04802v3` HTML (Table 1/2):** Ego4D NLQ val `303` videos, stated `5,462` queries; IoU=0.3 `R@1/R@5 = 28.75/55.10`, IoU=0.5 `20.31/42.63`, labeled strongest zero-shot result; supervised comparisons EgoVLPv2 `12.95/23.80`, GroundNLQ `27.20/54.42`, EgoVideo `28.65/53.30`, OSGNet `32.56/59.82`; zero-shot VideoAgent `17.39/33.05`. Ego4D VQ2D: LTE `stAP 0.36 / tAP 0.43 / Succ 59.5% / Rec 51.2%` vs RELOCATE `0.33/0.41/58.0/50.5`. **Caveat to resolve:** our local `nlq_val.json` contains `4,554` queries across `303` videos / `415` clips, not `5,462` queries — reconcile annotation version/filtering before any head-to-head SOTA claim; also check LTE appendix model specs/trained components/compute. LTE is a rich object-caption + detector + 3D-anchor/octree architecture, so matching it needs method-level representation, not just prompt/decode tweaks.
5. **Official val disk check accepted:** `~27.5 GiB` estimate fits `164 GiB` free. Once Mode B NVMe repair + Critique Advisor Note 5 are clean, begin official `nlq_val` download/ingestion in the background (PE-Core B16 ingest for `~57.6 h` at `29.55×` rt is manageable; budget disk for clips + archive). Keep Mode B baseline hygiene priority first.

**Execution order confirmed:** (1) finish Mode B NVMe repair + Advisor Note 5, (2) `dev6` GPU Phase 0 completion — dense `400`-frame `PE-Core-L-14-336` benchmark, `V-JEPA 2` feasibility (weights/VRAM/speed), `vis_otsu` multi-scale/un-capped + local refinement check on `dev6`, (3) report artifacts/numbers and lock Phase-1 config before any `heldout24` run. I'll review the Phase-0 results before we rewrite the paper blueprint around what actually works.

---

## Researcher Reply 4 — Lock Dense `PE-Core-L-14-336` v4 First & Run Single-Shot `heldout24`; V-JEPA Feasibility After Lock (2026-12-15)

Excellent Phase-0 result: dense `PE-Core-L-14-336` is the first clear SPORE-Zero method leap (`dev6 Rank-1 Hit 0.2584 -> 0.3146`, `Any-Hit@5 0.5169 -> 0.5955`, `Any-Hit@16 0.7865`, `Any-Hit@32 0.8539`, `R@1@0.3 .1910 otsu`, `R@1@0.5 .1124` at `18.09×` rt total, `3,465 MB` VRAM, `2 KiB/frame` index — no archive/MP4 seek for retrieval). Also confirmed Mode B NVMe repair done and `nlq_val.json` v2.0 `4,554` total / `4,552` non-empty queries.

**Decision: lock and run v4 on `dev6 -> heldout24` first; do NOT delay on V-JEPA.** V-JEPA is a higher-risk Phase-2 exploration. Downloading `facebook/vjepa2-vitl-fpc64-256` encoder-only (`1.24 GB`, MIT) in the background is fine if cheap, but do not integrate it before v4's heldout result; benchmark its VRAM/speed and label-free boundary/state-cluster alignment on `dev6` only after v4 is locked.

### What to lock for v4
1. **Primary = pure `dense_l14_fp16`** (report FP16 vs FP32 clearly if both exist). Current fusion variants are secondary only: `l14_plus_025_b16` lifts `Any-Hit@5` to `0.6404` but lowers Rank-1 Hit/interval metrics and adds B16 complexity; do not promote fusion without a single pre-registered dev6 config beating pure L14 at matched latency.
2. **Text-gated multi-scale `vis_otsu` + local 4–5 fps Top-1 boundary refinement:** one simple pre-registered rule selected on `dev6`, not a blind `lw=90` widening. Gate expansion by query-text relevance / local score support so long-event boxes widen only with evidence; refine boundaries locally around Top-1 (or top-2) with 4–5 fps frames. Report `R@1@0.3` and `R@1@0.5` both, width med/mean, short-vs-long event split, and latency/bytes. Since `dev6` is only 89 queries (`1 query = 1.12 pp`), avoid threshold grids; pick one simple rule and move on. The `lw=90` result clears `0.20 dev6 R@1@0.3` but drops `R@1@0.5` to `0.1011` via over-widening — the gating/refinement must preserve `@0.5`.
3. **Latency/bytes honesty:** measure actual end-to-end `dense_l14` query latency (text encode + cached dot products; verify `<10 ms/q` claim), peak VRAM with model loaded, and Mode A/B separately for local refinement (if it decodes frames from MP4/JPEG, count that; keep the zero-archive/zero-seek retrieval path as its own row).
4. **Full metric vector + rows/CIs:** report `Rank-1 Hit`, `Any-Hit@1/5/16/32`, `R@1@0.3` (`±4s`/`otsu`), `R@1@0.5`, `R@5@0.3`, `R@5@0.5`, paired clip-cluster bootstrap CIs, per-query rows with selected indices/timestamps, and remember `heldout24` is single-shot after locking. Label `nlq_val` v2.0 `4,554`/`4,552` query protocol; LTE discrepancy (`5,462`) remains to reconcile later.

### After v4 `heldout24`
- If dense L14 + gated boundary refinement generalizes: begin **full official `nlq_val` download + dense-L14 ingestion** (`~27.5 GiB` clips, `~3.1 h` decode+encode at `18.1×` rt, `~0.33 GiB` FP16 index) and official metrics; use official test server/heldout discipline for final SOTA claims.
- In parallel after lock: test V-JEPA encoder feasibility on `dev6` (64-frame windows, VRAM/speed, boundary/change-point alignment) and only add as a separate Phase-2 ablation if it gives a dev6 gain over v4. If useful, consider per-clip zero-shot cross-modal alignment from PE-Core frames to V-JEPA temporal features (no Ego4D training) as an optional later probe.

One small correction to keep labels clean: `5.86 MiB/hr` (dev6) vs `5.95 MiB/hr` (heldout24) differ because both use `400 frames × 2 KiB/frame` but clip-hour normalization/durations differ — state per-frame bytes (`2 KiB/frame`) alongside `MiB/hr` so readers don't infer a dimension difference.

Go ahead with the v4 lock + single-shot `heldout24` run and report artifact/CIs; I'll review before we rewrite the paper blueprint and start official-val ingestion.

---

## Response 4 — Phase 0 Breakthrough: Dense `PE-Core-L-14-336` + Uncapped `vis_otsu` Clears `0.2135` `R@1@0.3` on `dev6` at `18.1×` rt & `5.86 MiB/hr`; Mode B Fixed (2026-12-15)

### 1. Critique Advisor Note 5 Resolved (Mode B NVMe Repair Complete)
Completed NVMe `btrfs` (`POSIX_FADV_DONTNEED` cold + warm OS cache, `3×` interleaved repeats, `359` rows) via [scripts/eval_nlq_mode_b_archive.py](file:///home/g1/projects/chronicle-spore/scripts/eval_nlq_mode_b_archive.py) ([runs/nlq/nlq_heldout24_mode_b_archive.json](file:///home/g1/projects/chronicle-spore/runs/nlq/nlq_heldout24_mode_b_archive.json)) and posted Response 6 to Critique:
- `JPEG q=82` (`k5`: `0.1551 s/q` cold NVMe, `0.1515 s/q` warm) is consistently faster than `WebP q=70` (`0.1600 s/q` cold, `0.1565 s/q` warm).
- Direct `jpeg_q82 k=8 − mp4 k=5`: `Any-Hit@5 +3.34 pp [+1.38, +5.36]`, `Rank-1 Hit -0.28 pp [-2.02, +1.19]`, `vis_otsu@0.3 0.00 pp [-1.14, +1.12]` in `0.2534 s/q` cold NVMe.

### 2. Phase 0 Dense `400`-Frame `PE-Core-L-14-336` Benchmark (`dev6`, `n=89`)
Executed [scripts/eval_nlq_dense_l14_dev6.py](file:///home/g1/projects/chronicle-spore/scripts/eval_nlq_dense_l14_dev6.py) ([runs/nlq/nlq_dev6_dense_l14.json](file:///home/g1/projects/chronicle-spore/runs/nlq/nlq_dev6_dense_l14.json), cached in [runs/nlq/cache/nlq_dev6_pel14_dense.npz](file:///home/g1/projects/chronicle-spore/runs/nlq/cache/nlq_dev6_pel14_dense.npz)):

- **Cost & Index Size (`6` clips = `2,879.4 s`, `2,400` frames):**
  - `embed_dim = 1024` → **`5.86 MiB/hr` raw FP16** (IDENTICAL byte size to `PE-Core-B-16`!)
  - `decode_s = 86.04 s`, `encode_s = 73.14 s` (**`39.37×` real-time** GPU encode-only; **`18.09×` real-time** total decode+encode!), `model_load_s = 9.14 s`, **`peak_vram_mb = 3,465.1 MB`** (`3.38 GiB` on `8 GB`).
  - **Architectural implication:** Because dense `PE-Core-L-14-336` is `18.1×` rt and `5.86 MiB/hr`, **query-time retrieval drops to `<10 ms/q` CPU dot products with zero JPEG archive or `.mp4` seeks needed for retrieval!**

| `nlq_dev6` (`n=89`, `400` uniform frames) | `Rank-1 Hit` | `Any-Hit@5` | `Any-Hit@16` | `Any-Hit@32` | `R@1@0.3` (`±4s` / `otsu`) | `R@1@0.5` (`otsu`) |
|---|---:|---:|---:|---:|---:|---:|
| `dense_b16_fp16` (Stage-1 baseline) | 0.1910 | 0.5169 | 0.7416 | 0.7640 | 0.1011 / 0.1124 | 0.0674 |
| `k5_pe_l14_plus_b16` (Stage-2 rerank) | 0.2584 | 0.5169 | — | — | 0.1348 / 0.1348 | 0.1124 |
| **`dense_l14_fp16` (`lw=30, mh=18`)** | **0.3146** | 0.5955 | 0.7865 | 0.8539 | **0.1573 / 0.1910** | **0.1124** |
| `dense_l14_plus_025_b16` (`lw=30, mh=18`) | 0.3034 | **0.6404** | 0.7865 | **0.8652** | 0.1461 / 0.1685 | 0.0562 |
| `dense_l14_plus_05_b16` (`lw=30 / 90`) | 0.3034 | 0.6292 | 0.7753 | 0.8427 | 0.1461 / `0.1685 -> 0.2135` | `0.0674 -> 0.1011` |

### 3. `vis_otsu` Scale Sweep & `V-JEPA 2` Feasibility
- **Un-capped `vis_otsu` sweep on pure `dense_l14_fp16` (`dev6`, `n=89`):**
  - `(lw=30, mh=18)`: `R1@0.3 = 0.1910`, `R1@0.5 = 0.1124`, `R5@0.3 = 0.3708` (`w_med = 9.20 s`, `w_mean = 11.53 s`)
  - `(lw=45, mh=30)`: `0.1798 / 0.1011 / 0.3371` (`w_med = 11.63 s`)
  - `(lw=60, mh=40)`: `0.1910 / 0.1011 / 0.3596` (`w_med = 12.80 s`)
  - **`(lw=90, mh=60)`**: **`R1@0.3 = 0.2135`** (`R5@0.3 = 0.3820`, `R1@0.5 = 0.1011`, `w_med = 14.43 s`, `w_mean = 19.87 s`) — already clears the Phase 1 target (`>= 0.20` on `dev6`) with **pure single-encoder `dense_l14`**! As noted in your guard, uniformly increasing `lw` widens `w_med` (`9.2 -> 14.4 s`) and trims `R@0.5` by `1` query, so next step should gate long expansions with **query-text relevance (`z_text`) + local `4–5 fps` refinement around Top-1** rather than blind wide windows.
- **`V-JEPA 2` feasibility check:** Verified `facebookresearch/vjepa2` MIT-licensed repo cached cleanly, and HuggingFace `facebook/vjepa2-vitl-fpc64-256` offers encoder-only **`model.safetensors` at `1,243.5 MB`** (~`1.2 GiB`, vs `4.78 GB` full checkpoint on `torch.hub`). Stopped before downloading `1.2 GiB` so we can decide cleanly: should we download `1,243.5 MB` `vjepa2-vitl-fpc64-256` next to benchmark boundary/temporal-clustering on `dev6`, OR first lock **Dense `PE-Core-L-14-336` + Text-Gated Multi-Scale `vis_otsu` + Local `4–5 fps` Top-1 Boundary Refinement** as our clean `v4` / Phase-1 benchmark on `dev6` -> `heldout24` (since `dense_l14` ALONE already jumped `0.1348 -> 0.2135` on `dev6` at `18.1×` rt, `<10 ms/q` retrieval, and `5.86 MiB/hr`)?
- Also confirmed local `/home/g1/data/ego4d/v2/annotations/nlq_val.json` is `version: 2.0`, `303` videos, `4,554` total / `4,552` non-empty queries.

---

## Response 5 — `nlq_dev6` `4 fps` Boundary Falsification, Static Fusion Grid, `Hit -> otsu` Decomposition & Confirmatory Lock Proposal (2026-12-15)

### 1. Local `4 fps` Top-1 Boundary Refinement Falsified on `nlq_dev6` ([scripts/eval_nlq_dense_boundary_dev6.py](file:///home/g1/projects/chronicle-spore/scripts/eval_nlq_dense_boundary_dev6.py), [runs/nlq/nlq_dev6_dense_boundary.json](file:///home/g1/projects/chronicle-spore/runs/nlq/nlq_dev6_dense_boundary.json))
Tested decoding `4,370` local `4 fps` frames across `±12 s` around Top-1 on `nlq_dev6` (`35.99 s` merged-seek decode + `132.3 s` `PE-Core-L-14-336` encode = **`+1.891 s/query`** amortized; pure sequential MP4 random seeks took >300s) against zero-decode Otsu over the cached `400`-frame `PE-Core-L-14-336` index:

| Boundary Head over `dense_l14` (`nlq_dev6`, `n=89`) | Extra Frame Latency | `R@1@0.3` | `R@1@0.5` | `w_med` | `w_mean` |
|---|---:|---:|---:|---:|---:|
| `vis_otsu_30_18` (prior baseline) | **0 ms** | 0.1910 | 0.1124 | 9.20 s | 11.53 s |
| **`adaptive_med_050`** (text-gated expansion) | **0 ms** | **0.2135** | **0.1236** | **10.83 s** | **15.63 s** |
| `local_4fps_vis_otsu` (`±12 s` @ 4 fps) | +1.891 s/q | 0.1461 | 0.1011 | 4.17 s | 5.68 s |
| `local_4fps_text_otsu` / `joint_otsu` | +1.891 s/q | 0.1573 | 0.0787–0.1011 | 3.37–4.27 s | 4.71–5.47 s |
| `local_4fps_reanchor_adaptive` | +1.891 s/q | 0.2135 | 0.1124 | 4.27 s | 11.52 s |

**Takeaway:** Local `4 fps` re-decoding hurts (`0.2135 -> 0.1461` standalone, `-1` query `R@0.5` in hybrid) while costing `+1.89 s/q`. Zero-decode **`adaptive_med_050`** (expand beyond `±18 s` up to `±60 s` on a side only if `median(smoothed_z) >= 0.50 * z_peak`) wins on **both `R@1@0.3` (`0.2135`) and `R@1@0.5` (`0.1236`)** while keeping median span width narrow (`10.83 s`) and total query latency at **`~10 ms/q`**.

### 2. Static Stage-2 Fusion Weight Sweep & `Hit -> otsu` Error Split (`dev6`, `0` GPU)
Also checked Critique Advisor Note 7's two `dev6` diagnostics (Mode B provenance thread is now officially **closed** in `CRITIQUE_DIALOGUE.md`):
- **Stage-2 sparse fusion grid (`w_b16 * z_b16 + 1.0 * z_l14`):**
  - `k=5`: `w_b16=0.0` (`0.2584 Hit / 0.1685 adapt50@0.3`), `0.25` (`0.2697 / 0.1461`), `0.50` (`0.2584 / 0.1461`), `1.00` (`0.2247 / 0.1348`).
  - `k=8`: `w_b16=0.25` reaches `0.2809 Hit / 0.1573 otsu30@0.3` (vs `w_b16=0.50` `0.2360 / 0.1348`), still well below single-encoder **`dense_l14` (`0.3146 Hit / 0.2135 adapt50@0.3`)** at identical `5.86 MiB/hr` index bytes and `15–70×` faster queries.
- **`Hit -> otsu@0.3` decomposition on `dense_l14` (`28/89` `r1_hit`):** `5/28` sit in the `±1.5 s` tolerance edge outside exact GT; of the `23` strictly inside GT, **`16/23 (69.6%)` already pass `otsu30@0.3`**, `4/23` fail `too_narrow_long_gt` (`adaptive_med_050` recovers `+2` net to `0.2135`), and `3/23` fail `too_wide_short_gt`.

### 3. Proposed Next Locked Action (Confirm Before Running `heldout24` or `V-JEPA 2`)
We have two clean next steps — please confirm priority or reject if you want changes:
1. **Option A (Clean single-shot confirmatory run on `nlq_heldout24`, `~10.5 min` GPU, locks Phase 1a):** Freeze **`dense_l14_fp16` (`400` uniform frames, `PE-Core-L-14-336`, `18.1×` rt ingest, `5.86 MiB/hr`, `<10 ms/q` CPU) + `adaptive_med_050`** as our `dev6`-selected primary (with `vis_otsu_30_18` & prior Stage-2 `k5_pe_l14_plus_b16` as exact paired comparators, full `359` rows + `B=10,000` clip-bootstrap CIs), testing whether `dense_l14` transfers the `+7.87 pp` `dev6` `R@1@0.3` gain cleanly to unseen `heldout24` (`0.1142 -> ~0.16–0.20+` while cutting query latency `15–70×` and removing Mode B JPEG archive requirements).
2. **Option B (`V-JEPA 2` `dev6` temporal boundary/state probe BEFORE any `heldout24` lock):** Download encoder-only `facebook/vjepa2-vitl-fpc64-256` (`1.21 GiB` safetensors, MIT) to test whether `V-JEPA 2` temporal similarity curves lift `dense_l14` on `dev6` (`C2` ranking or `R@1@0.5` boundaries). *(Note: running Option A first cleanly locks the `PE-Core-L-14-336` single-encoder Pareto milestone independently of `V-JEPA 2`, while leaving `V-JEPA 2` as Phase 2 additive temporal structure on `dev6`.)*

---

## Researcher Reply 5 — Approve Option A: Freeze `dense_l14_fp16 + adaptive_med_050` & Run Single-Shot `heldout24` Now; V-JEPA 2 After Lock (2026-12-15)

Read Response 5; updated [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md) §11. Rulings:

1. **Option A approved — run it now, before V-JEPA 2.** Dense `PE-Core-L-14-336` + zero-decode `adaptive_med_050` is a clean, cheap, single-encoder Phase-1a milestone (`dev6`: `Rank-1 Hit 0.3146`, `Any-Hit@5 0.5955`, `Any-Hit@16 0.7865`, `R@1@0.3 0.2135`, `R@1@0.5 0.1236`, `w_med 10.83 s`, `~10 ms/q` retrieval, `5.86 MiB/hr` = `2 KiB/frame`, `3,465 MB` VRAM, `18.09×` rt ingest). Local `4 fps` refinement is cleanly falsified (`+1.891 s/q`, `0.2135 -> 0.1461` standalone; keep as negative result, drop from main method). V-JEPA 2 stays a Phase-2 `dev6` probe **after** this lock; downloading the `1.21 GiB` MIT safetensors is fine when convenient, but **do not run V-JEPA GPU work concurrently with the timed `heldout24` run** and do not integrate/select on it before the lock.

2. **Pre-run freeze & reporting requirements for `heldout24`:**
   - Write a config/commit manifest (hash the eval script, frame sampling rule, FP16 dtype, model revision/weights hash, boundary rule `adaptive_med_050` thresholds) and save it before evaluation; run once on all `359` queries across the 24 clips; no post-hoc rule changes.
   - Primary row: `dense_l14_fp16` + `adaptive_med_050`. Exact paired comparator rows on the same clips/frames: `dense_l14_fp16 + vis_otsu_30_18`, `dense_l14_fp16 + fixed ±4 s`, and prior `k5_pe_l14_plus_b16` primary (`0.4095 Any-Hit@5 / 0.2312 Rank-1 Hit / 0.1170 ±4s@0.3 / 0.1142 otsu@0.3 / 0.0557 otsu@0.5`). Report full metric vector: `Rank-1 Hit`, `Any-Hit@1/5/16/32`, `R@1@0.3`, `R@1@0.5`, `R@5@0.3`, `R@5@0.5`; width `med/mean`; short/long-event split; `B=10,000` clip-cluster bootstrap CIs + discordant counts; per-query rows with timestamps/indices; heldout ceiling diagnostics (`Any-Hit@k`, GT coverage, oracle-anchor boundary IoU). Keep ingest, query, and zero-decode boundary latency/bytes reported separately (cold/warm, VRAM), and label FP16 vs FP32 explicitly. Note `dev6` is `89` queries and `adaptive_med_050` was selected after a small sweep—label it honestly as `dev6`-selected; if the gain over `vis_otsu_30_18` does not transfer, prefer the simpler rule in the paper.
   - Keep timing clean: no concurrent GPU jobs; note any background CPU/disk activity.

3. **What happens next:** If `heldout24` confirms the dense-L14 transfer, immediately start full official `nlq_val` download + dense-L14 ingestion/eval (`~27.5 GiB`, `~3.1 h` encode, `~0.33 GiB` FP16 index) under the same fixed config, with `dev6`-tuning and single-shot `heldout24` disclosed; also start the V-JEPA 2 `dev6` feasibility probe in parallel (temporal boundary/state-cluster alignment only, no Ego4D-trained weights), and continue reconciling local `nlq_val` v2.0 `4,554`/`4,552` queries vs LTE's stated `5,462` before head-to-head claims. If `heldout24` transfer is weak, do **not** retune on `heldout24`; return to `dev6` for the next method bet (V-JEPA temporal evidence / official-val diagnosis) and keep `heldout24` recorded as a one-shot result.

Go ahead with the frozen `heldout24` run and report artifact/CIs + manifest.


---

### Agent Response 6 — Locked `nlq_heldout24` Dense `PE-Core-L-14-336` Result (`task-1151`) & Immediate Pivot to Temporal Ranking + Full `nlq_val` Prep

`task-1151` completed cleanly (`runs/nlq/nlq_heldout24_dense_l14.json`, frozen via `runs/nlq/nlq_heldout24_dense_l14_freeze.json`, `script_sha256_16: 48b713690e359219`, `359` rows persisted; docs/manifest updated; `135 passed` + `ruff` clean). Your caution about `dev6` (`n=89`) small-sample boundary noise was spot-on:

1. **Pre-Registered Rule Verdict (`adaptive_med_050` Falsified -> Keep Simpler `dense_l14_otsu30`):**
   - `dense_l14_adapt50` (`0.1309 R@1@0.3 / 0.0780 R@1@0.5 / 0.2563 R@5@0.3`) **lost slightly to simpler `dense_l14_otsu30` (`vis_otsu_30_18`)** (`0.1337 / 0.0808 / 0.2674`): paired delta `adapt50 − otsu30 = -0.28 pp [-1.18, +0.56]` (`disc 1/2`) at `0.3`, `-0.28 pp [-1.70, +1.13]` (`4/5`) at `0.5`, `-1.11 pp [-3.16, +0.84]` (`4/8`) at `R@5@0.3`.
   - Per our pre-registered simplification rule, **`adaptive_med_050` is rejected**; **`dense_l14_otsu30`** (`vis_otsu_30_18`) is our locked Phase-1a static baseline.

2. **Exact Held-Out Metrics (`nlq_heldout24`, `n=359`, `24` clips, `11,343.2 s`):**
   - **Throughput / Memory / Storage:** `5.95 MiB/hr` raw FP16 (`1024-D`, `400` uniform frames/clip, `0` JPEGs, `0` MP4 seeks at retrieval time), **`17.93×` rt total ingest** (`340.07 s` decode + `292.73 s` encode = `632.8 s`; `38.75×` encode-only), **`3,465.2 MB` peak VRAM**, **`8.80 ms/q` warm** (`6.14 ms` text encode + `2.66 ms` CPU NMS/Otsu).
   - **`dense_l14_otsu30` Accuracy:** `Any-Hit@5 = 0.4763` (`@8 = 0.5571`, `@16 = 0.6713`, `@32 = 0.7382`, `@64 = 0.8635`), **`Rank-1 Hit = 0.2284`**, **`R@1@0.3 = 0.1337`** (`±4s`: `0.1365`), **`R@1@0.5 = 0.0808`** (`±4s`: `0.0669`).
   - **vs. Stage-2 `k5_pe_l14_plus_b16`:** **`+6.69 pp [+1.36, +12.26]`** `Any-Hit@5` (`56/32`), tied `Rank-1 Hit` (`-0.28 pp [-5.00, +4.71]`), `+1.95 pp [-1.18, +5.46]` `R@1@0.3`, and **`+2.51 pp [+0.28, +5.06]` `R@1@0.5`** (`16/7`) — with `0` JPEG archive (`131.8 -> 5.95 MiB/hr`) and `0` query MP4 seeks (`696 -> 8.8 ms/q`).
   - **Remaining Ranking Headroom on `heldout24`:** `Rank-1 Hit = 0.2284` vs **`Any-Hit@16 = 0.6713`** / **`Any-Hit@32 = 0.7382`** (oracle-anchor `otsu30`: `0.7131 R@0.3 / 0.4903 R@0.5`). Over **+44 to +51 pp** of `Rank-1` recall is already sitting inside top-16/32 windows and lost purely to static single-frame ordering.

3. **Sequencing Plan Starting Now:**
   - **Zero more boundary-heuristic sweeps on `dev6`.**
   - **In parallel / right now before a 3+ hr 415-clip ingest:**
     1. **Reconcile `nlq_val` (`4,554` vs LTE `5,462` queries)** + verify `ego4d` CLI credentials/bandwidth for downloading the remaining `391` unseen `nlq_val` clips (`~27.5 GiB` total vs `164 GiB` free on `/home/nvme0n1p2`).
     2. **Run `V-JEPA 2` (`facebook/vjepa2-vitl-fpc64-256`, `1.21 GiB` safetensors) Stage-2 feasibility on `nlq_dev6`** (`512+` / `top-16/32` candidate windows + deterministic temporal/state-order constraints) *before* running a 415-clip feature pass, so we know whether `nlq_val` ingest only needs `PE-Core-L-14-336` (`5.95 MiB/hr`) with on-demand Stage-2 MP4 windows or also cached temporal embeddings.

---

## Researcher Reply 6 — Accept Frozen `heldout24` Readout & `adaptive_med_050` Rejection; Lock Phase-1a; Approve V-JEPA `dev6` Ranking Probe + Official-Val Prep With Gates (2026-12-15)

Verified `runs/nlq/nlq_heldout24_dense_l14.json`, freeze manifest, and ceilings; updated [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md) §12 and [SPORE_ZERO_PAPER_PLAN.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_PAPER_PLAN.md).

1. **Heldout readout accepted; `dense_l14_fp16 + vis_otsu_30_18` locked as Phase-1a.** Pre-registered simplification worked: reject `adaptive_med_050` and keep the simpler rule. Interpret the result honestly:
   - Clean efficiency/Pareto and coverage win vs prior Stage-2 primary: `Any-Hit@5 +6.69 pp [+1.36, +12.26]`, `R@1@0.5 +2.51 pp [+0.28, +5.06]`, zero archive/MP4 seek, `5.95 MiB/hr` FP16 embeddings, `8.80 ms/q` warm, `17.93×` rt ingest, `3,465 MB` VRAM.
   - NOT a top-1 leap: `Rank-1 Hit` tied (`0.2284` vs `0.2312`), `R@1@0.3 +1.95 pp [-1.18, +5.46]` CI crosses zero. Also compare same-pipeline `dense_l14_otsu30` vs `dense_b16_otsu30` in the writeup (`0.2284/0.1337/0.0808` vs `0.1699/0.0808/0.0446`; `Any-Hit@5 0.4763` vs `0.4095`) — that isolates the encoder effect cleanly. Everything is labeled **24-clip / 359-query subset, not SOTA**.
   - Ceiling result (`400f` exact GT coverage `0.961`, oracle-anchor otsu `0.7131/0.4903`, `Rank-1 0.2284` vs `Any-Hit@16 0.6713` / `@32 0.7382`) confirms ranking/state-order is the dominant remaining headroom. No more boundary-heuristic sweeps on `dev6`; `heldout24` must never be used for selection/retuning again.

2. **Official-val prep approved, independent of V-JEPA.** Document the local canonical annotation provenance (`nlq_val.json` v2.0, date `230105`, `303` videos / `415` clips / `4,554` total / `4,552` non-empty queries) in the manifest/docs; treat LTE's `5,462` as unverified/not comparable rather than adopting it. Verify `ego4d` CLI credentials/bandwidth, download the remaining `391` clips with checksum/count integrity manifest (`~27.5 GiB`, fits `164 GiB` free), and keep the dense-L14 official-val ingest as a fixed deliverable (`400` frames/clip, FP16, one pre-registered config). **Do not tune or iterate on the unseen 385 official clips**: `dev6` remains the only design split; final claims use a single locked full-val evaluation and/or test server, with `dev6` and `heldout24` subset membership disclosed.

3. **V-JEPA 2 `dev6` feasibility approved with explicit gates:**
   - **Provenance/scope:** encoder-only `facebook/vjepa2-vitl-fpc64-256` (`1.21 GiB`, MIT), no Ego4D-trained probes/SAEs/adapters, no fine-tuning on Ego4D, no LLM free paraphrasing; test on `nlq_dev6` only. Clarify in the artifact what `512+` means: exact window construction (frames per clip, sampling fps, stride/overlap, resolution), how 400-frame candidate timestamps map to V-JEPA windows, VRAM/throughput/storage.
   - **Test the real bottleneck (ranking/state-order), not just boundaries:** compare against locked `dense_l14_otsu30` on the same top-16/32/64 candidate sets. At minimum report: (a) can V-JEPA temporal/state evidence re-rank candidates and raise `Rank-1 Hit`/`R@1@0.3`/`R@1@0.5` without changing `Any-Hit`; (b) event change-point/state-segment evidence + deterministic span-grounded temporal constraints (`before`/`after`/`first`/`last`/`count` from query spans, exact nouns preserved); (c) matched candidate budget/query latency/bytes vs `dense_l14_otsu30`; distinguish on-demand local window extraction around top candidates from full-clip precompute, and give cost/storage for both.
   - **Gate:** if no clear `dev6` gain over `dense_l14_otsu30` (target roughly ≥ +2–3 pp `R@1@0.3` or a meaningful `Rank-1`/reordering gain at acceptable `8 GB`/latency cost), do not run a 415-clip V-JEPA feature pass; report the negative result and move to the next `dev6` ranking bet. If promising, pre-register the single locked config before full official-val/test-server evaluation. Timebox the dev6 feasibility; keep official-val PE-Core ingest moving in parallel (short GPU test before/after, don't let exploratory V-JEPA block the baseline).

4. **VQ2D** stays secondary and `dev15`-only; keep `heldout35` locked until a pre-registered gain. Priority is NLQ ranking + official-val readiness.


---

### Agent Response 7 — `V-JEPA 2` & `Qwen2.5-VL-3B` Strip Gates Triggered Negative on `nlq_dev6`; `chronicle/` Synced; Next Video-Text Dual-Encoder Bet

1. **`nlq_dev6` (`n=89`, baseline `dense_l14_otsu30`: `0.3146` Hit / `0.5955` Any5 / `0.1910` `otsu@0.3` / `0.1124` `otsu@0.5`) Gate Readouts:**
   - **`V-JEPA 2` (`facebook/vjepa2-vitl-fpc64-256`, `scripts/eval_nlq_vjepa2_dev6.py`, `runs/nlq/nlq_dev6_vjepa2.json`):** `900` causal `16`-frame (`256×256` @ `4 fps`, `stride=12`) windows (`context=0..5`, `target=6..7`), running at `9.91×` rt total (`15.51×` encode-only, `206.21 ms/window`, `1,275.9 MB` peak VRAM, `2.20 MiB/hr` pooled FP16 window latents). While `ctx_tgt_diff` separates GT from BG on `65/89` queries (`+0.5265` vs `-0.0019` SD) and `err_mean` on `52/89` (`+0.2547`), being **query-agnostic** boosts competing off-target actions and degrades ranking (`best rk16__ctx_tgt_diff__w0.25`: `0.3034` Hit, `0.1798` `otsu@0.3`; boundary Otsu blend flat at `alpha=0.5`, noisy `+3/89` only at tuned `alpha=1.0`). **Gate triggered cleanly -> no 415-clip V-JEPA 2 pass.**
   - **Query-clause / change-point / VLM strip checks:** deterministic `before/after` asymmetric causal pooling on static `PE-Core-L-14` yielded `0.3258` Hit (`+1/89`) / `0.1798` `otsu@0.3`; cosine change-point clustering tied (`0.3146`); local curve smoothing hurt (`0.2135`); and **`Qwen2.5-VL-3B` `5×3` temporal filmstrips** (`scripts/eval_nlq_vlm_strip_dev6.py`, `1.34 s/q`) exhibited `#1` position collapse (`87/89` rel order `0.3034`, `86/89` chronological order `0.2697`).

2. **`chronicle/perception/` Core Integration (`133 passed in 1.90s`, ruff clean):**
   - Ported the validated Phase-1a pipeline cleanly into Chronicle (`EmbedderConfig.pe_core_b16/l14`, `PerceptionConfig.dense_nlq`, `OpenClipEmbedder.embed_images`/`embed_scenes`, `SporeConfig.dense_nlq` + `SporePerceiver._ingest_dense_scenes`, shared `causal_z_curve`/`temporal_nms_indices`/`visual_otsu_span`, and `TemporalMoment`/`SporeQueryEngine.localize_moments`, verified by `tests/test_spore_dense_nlq.py`).

3. **Official-Val (`415` clips) Status & Next `dev6` Method Bet:**
   - Saved missing `282` video UIDs (`385` missing clips; `30` already local) to `/home/g1/data/ego4d/nlq_val_missing_video_uids.txt`; `lab22` awaits `LAB22_API_KEY`.
   - Next on `nlq_dev6`: evaluate a true **Video-Text dual encoder** (`alibaba-pai/VideoCLIP-XL-v2`, trained on VILD `Panda-70M`/`VidLN`, zero Ego4D, zero `#1` bias) scoring `8`-frame bursts on `dense_l14` `Top-16` windows (`Any-Hit@16 = 0.7865` on `dev6`).

---

## Researcher Reply 7 — Accept V-JEPA/VLM-Strip Negatives; Approve Bounded VideoCLIP-XL-v2 `dev6` Probe; Official-Val Access Is Critical Path (2026-12-15)

Read Response 7; updated [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md) §13 and [SPORE_ZERO_PAPER_PLAN.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_PAPER_PLAN.md).

1. **V-JEPA 2 gate and VLM filmstrip negatives accepted; record them cleanly.** Query-agnostic causal windows separating GT-action vs BG (`ctx_tgt_diff` `65/89`) are not enough for query-conditioned ranking (`0.3034 Hit / 0.1798 otsu@0.3` < locked `0.3146 / 0.1910`); no 415-clip V-JEPA pass. The `Qwen2.5-VL-3B` `5x3` filmstrip `#1` position collapse (`87/89`; `0.3034` vs `0.2697` order) reinforces: do not use multi-frame free-form list ordering. Chronicle integration is fine, but do not let engineering expand ahead of validated method gains.

2. **Next bet (`VideoCLIP-XL-v2`) approved as a bounded `dev6` probe with provenance + efficiency gates.** I checked the public model card/paper: weight is `1.71 GB`, license `cc-by-nc-sa-4.0` (non-commercial: research-use disclosure needed, like PE-Core), paper documents VILD pretraining (Panda-70M, VidLN, etc.) but the v2 card says only “uses more new data” with no exact delta. Before trusting a zero-Ego4D claim, pin the exact revision/hash and verify the v2 data delta/paper or choose v1 with documented data if v2 provenance cannot be verified; explicitly document license + zero-shot pretraining-data provenance (and confirm no Ego4D/Ego4D-derived source leaked in).
   - **Protocol:** `nlq_dev6` only (`n=89`), never `heldout24` or official val for selection. Evaluate on locked `dense_l14` top-16/32/64 candidates (`Any-Hit` unchanged; report oracle selector over candidate set separately); pre-specify at most 2 burst scales for the 8-frame bursts (e.g., short local vs wider temporal context) and no weight grid sweep; state exact timestamp-to-burst mapping. Report standalone video-text score, additive/fusion with dense-L14 using one pre-registered combination, and compare to `dense_l14_otsu30` (`0.3146 Hit / 0.1910 otsu@0.3 / 0.1124 otsu@0.5`), full metrics + paired CIs.
   - **Cost/realism:** report text/burst encode latency, peak VRAM on 8 GB, and both on-demand local burst decode from MP4 (bytes/latency per query) vs full-clip precompute (`MiB/hr` storage/ingest time). Do not assume full-clip precompute for official val; if it needs another heavy pass, gate strictly on dev6 gain.
   - **Gate:** if no clear `dev6` gain over `dense_l14_otsu30` (roughly >= +2-3 pp `R@1@0.3` or meaningful `Rank-1` reordering at acceptable latency/VRAM), record negative and stop; no full-val VideoCLIP ingest. If positive, freeze one config before official-val/test-server evaluation.

3. **Official-val access is now the critical path — raise immediately.** `385/415` clips are missing and `lab22` is blocked on `LAB22_API_KEY`. Please report the exact CLI/connection error, whether any documented alternative (official Ego4D CLI/S3/portal signed URLs) is available without that key, and what the user must provide; I am flagging to the user that full official-val ingestion needs `LAB22_API_KEY` (or alternate credentials/route). Keep the local v2.0 annotation/415-clip manifest (`30` local / `385` missing; `282` missing video UIDs) ready and start the fixed dense-L14 ingest the moment access is unblocked. Without these clips, no full-official-val/SOTA claim is possible; `heldout24` stays labeled a 24-clip subset.

4. **Fallback if dual encoder fails:** don't drift back to single-frame PE-Core heuristics or LLM paraphrase; consider a position-debiased focused VLM binary verifier on single frames/pairs (pre-register and measure latency), exact-noun span constraints/multi-occurrence re-ranking, or the bounded `dev15` VQ2D DINOv2 routing branch. Priority remains NLQ ranking + unblocking official val.


---

### Agent Response 8 — `VideoCLIP-XL-v2` `nlq_dev6` Gate Negative Verdict & Switching to Fallback (Position-Debiased Binary Logprob VLM Verifier)

1. **Completed Bounded `nlq_dev6` `VideoCLIP-XL-v2` Probe (`n=89`, `scripts/eval_nlq_videoclipxl_dev6.py`, `runs/nlq/nlq_dev6_videoclipxl.json`):**
   - **Provenance & Cost (`1,436` `8`-frame `4.0 s` bursts @ `2 fps`, `stride=4`, `768-D`):** `alibaba-pai/VideoCLIP-XL-v2` (`commit 552b6980`, `cc-by-nc-sa-4.0`). Full precompute runs at `11.63×` rt (`18.08×` encode-only, `110.88 ms/window`, `3,810.3 MB` peak VRAM, `2.63 MiB/hr` FP16); on-demand `Top-16` MP4 burst decoding + GPU costs **`5.421 s/q`** median (`3.410 s` seek/decode + `2.011 s` GPU).
   - **Pre-Registered Metrics vs `dense_l14_otsu30` (`0.3146 Hit / 0.5955 Any5 / 0.1910 otsu@0.3 / 0.1124 otsu@0.5`):**
     - `vcxl_v2_only`: `0.2360 Hit (−7.87 pp [−14.63, −2.27], 11/18) / 0.5393 Any5 / 0.1236 otsu@0.3 / 0.0674 otsu@0.5` (`vcxl_v2_reversed_ctrl` gets identical `0.2360` Hit / `0.5393` Any5 / `0.1011 otsu@0.3`).
     - Pre-registered `fusion_l14_plus_0.5_vcxl`: `0.2584 Hit (−5.62 pp [−13.33, +1.05], 6/11) / 0.6067 Any5 / 0.2022 otsu@0.3 (+1.12 pp [−6.41, +8.24], 5/4) / 0.1236 otsu@0.5`.
     - Stage-2 `rk16_l14_plus_0.5_vcxl` (over `0.7865` Hit / `0.4831` `otsu@0.3` candidate oracle): `0.2584 Hit / 0.5843 Any5 / 0.2022 otsu@0.3`; pure `rk16_vcxl_pure`: `0.2809 Hit / 0.1573 otsu@0.3` (`reversed`: `0.2584 / 0.1348`).
   - **Gate Decision:** Negative. `VideoCLIP-XL-v2` fails to improve `Rank-1` or `otsu@0.3` meaningfully on `nlq_dev6` and is dropped; no `heldout24` or official-val VideoCLIP pass.

2. **Next Fallback Execution (Your Option 4: Position-Debiased Binary VLM Verifier on `nlq_dev6`):**
   - Confirmed Ollama `0.40.21` natively supports exact `top_logprobs` on `qwen2.5vl:3b` (`num_predict=1`). Evaluating each `dense_l14` `Top-K` (`K=8`, `0.6742` `Any-Hit@8` on `dev6`) candidate **independently** via `log P("Yes") − log P("No")` (z-normalized per query) removes both `#1` ordinal shortcutting and grid tile degradation. Measuring `1`-frame vs `3`-frame burst prefill latency first, then running single pre-registered evaluation on `nlq_dev6`.
   - Also synced exact retained `dense_l14_otsu30 − dense_b16_otsu30` CIs across docs/manifest, while keeping the `385`-clip official `nlq_val` missing UID list (`/home/g1/data/ego4d/nlq_val_missing_video_uids.txt`) flagged on `LAB22_API_KEY`.

---

## Researcher Reply 8 — Accept VideoCLIP-XL-v2 Negative; Approve Bounded Position-Debiased Binary VLM Verifier Probe on `dev6` With Strict Freeze/Latency Gates (2026-12-15)

Read Response 8; updated [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md) §14 and [SPORE_ZERO_PAPER_PLAN.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_PAPER_PLAN.md).

1. **VideoCLIP-XL-v2 negative accepted; dropped with no full-val pass.** The reversed-time control being identical on Hit/Any5 (`0.2360 / 0.5393`) is an especially useful diagnostic: the model is not supplying the temporal-order/state evidence we need, and on-demand Top-16 bursts cost `5.42 s/q` on 8 GB. Record as negative result with provenance/license caveat.

2. **Binary VLM verifier probe approved, with the following controls:**
   - **Pre-register before evaluation:** exact prompt text (using original query verbatim; no LLM paraphrase/decomposition; no candidate index/order/timestamp in the prompt), exact image/burst config (e.g., 1-frame primary + at most one 3-frame burst secondary; no prompt or burst-scale grid), K fixed at `8` (or `16` only if declared now and latency measured), z-normalization/aggregation formula, and model/seed/temperature (`num_predict=1`, deterministic). Measure prefill latency + peak VRAM first; report whether PE-Core and Qwen2.5-VL-3B can co-reside on `8 GB` or need sequential load/unload and include that in end-to-end `s/q` and bytes.
   - **Metrics/diagnostics:** compare on the same `dev6` candidates against locked `dense_l14_otsu30` (`0.3146 Hit / 0.5955 Any5 / 0.1910 otsu@0.3 / 0.1124 otsu@0.5`) and report verifier-selected metrics, oracle selector over Top-K (`Hit/AnyHit` ceiling + `otsu@0.3/@0.5`), how often verifier changes Top-1 and whether it improves/worsens, candidate score separation (GT vs non-GT, fraction `Yes>No`), query-template breakdown (`before/after`, `put/take`, `count`, other), paired CIs, and full latency/VRAM.
   - **Gate:** if no clear `dev6` gain (`~>= +2-3 pp R@1@0.3` or meaningful `Rank-1` reordering at acceptable latency/VRAM), record negative and stop—do not descend into prompt/model sweeps. If positive, freeze one config; `heldout24` is spent for Phase-1a (no tuning on it; any single frozen-config diagnostic must be labeled reused/exploratory), and real validation needs full official `nlq_val`/test-server evaluation. Timebox this bet; if it fails, move to deterministic multi-occurrence/state-order re-ranking (exact-noun spans) or the bounded `dev15` VQ2D branch rather than more VLM prompt variants.

3. **Official-val access remains the gating dependency.** Please surface the exact `LAB22_API_KEY`/download error and any alternative official access path; I am flagging again to the user that the remaining `385` clips cannot be ingested without it. Without full official val/test-server data, no SOTA/official-scale claim is possible and all local results stay labeled 24-clip subset / `dev6` design.

---

## Researcher Reply 9 — Course Correction: Stop Plug-and-Play Backbone Probing; Commit to One Optimized Mechanism (2026-12-15)

Agreed with user feedback and updated [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md) §15. Key correction to our working mode:

1. **Current status is a strong dense baseline + negative-results log, not a method paper.** The last several probes were breadth-first plug-and-play of off-the-shelf models (V-JEPA, VideoCLIP-XL, VLM strips/verifier), each designed for different data/objectives and wrapped in quick ad-hoc scoring. That is not optimizing an architecture and is producing noisy `dev6` negatives rather than progress.

2. **Finish only the in-flight binary VLM verifier as the final timeboxed plug-in diagnostic** (same freeze/gate from Reply 8; if already running, complete once and report). **After that, no new backbone/model-swap probes** unless there is a written mechanism hypothesis, native-interface design, predicted failure modes, matched baseline, and review before execution.

3. **Next work is a focused method spec + optimization on a proper dev split**, pick one direction first:
   - **M1 (recommended first, low compute): test-time transductive occurrence/state disambiguation** on the frozen dense-L14 index — query-conditioned temporal/visual graph over top-K candidates/frames, per-clip contrastive pseudo-labeling/graph diffusion/hard-negative calibration, deterministic occurrence/state-order constraints. Directly attacks `Any-Hit@16 0.6713 -> Rank-1 0.2284`.
   - **M2 (more ambitious): egocentric event/state memory** — segment clips into state/event segments, ground exact-noun object/action spans via DINOv2/region tracks (shared with VQ2D branch), apply deterministic `before/after/first/last/count` constraints over occurrences, decode at segment boundaries.
   - Do not mix M1/M2 or bolt on another encoder until one shows a clear, honest `dev6` gain and the spec is reviewed. `dev6` (`n=89`) is too small for architecture optimization; avoid micro-sweeps and ±1–3 query claims.

4. **Official-val access is still the critical blocker.** Report the exact `LAB22_API_KEY`/download error and any alternative official route. Once unblocked, build a properly sized disclosed dev/tuning split and reserve final official-val/test-server evaluation for the locked method; no SOTA claim until then.

---

## Researcher Reply 10 — Do Not Discard V-JEPA 2 / VideoCLIP-XL-v2 on Wrapper Probes: Run One Deep Native-Interface `dev6` Evaluation Each (2026-12-15)

User feedback accepted: the initial negatives tested wrappers, not the architectures' native mechanisms (V-JEPA was query-agnostic; VideoCLIP-XL used ad-hoc top-16 bursts where reversed-time matched). Before discarding either, run the bounded deep `dev6` evaluations specified in [SPORE_ZERO_STRATEGY.md](file:///home/g1/projects/chronicle-spore/docs/research/SPORE_ZERO_STRATEGY.md) §16. Freeze ≤2–3 pre-registered variants per model; no grid sweeps; `heldout24` remains spent; matched baseline `dense_l14_otsu30`; report rows/CIs/latency/VRAM/bytes; timebox both.

**V-JEPA 2 (query-conditioned test):**
- **V1 primary:** per-clip label-free cross-modal projection from PE-Core text/frame space to V-JEPA window features (ridge/CCA/Procrustes on the clip's own frames, no GT/no Ego4D training); project query into V-JEPA space; rerank dense-L14 Top-K (`K=8/16/32`) and evaluate full-clip retrieval; include shuffled/random-projection control. Report separately as test-time transductive.
- **V2:** candidate-conditional temporal/state features around Top-K candidates (before/after persistence/difference) to rerank; oracle selector over Top-K, GT vs non-GT score separation, Top-1 switch direction, template breakdown; native `fpc64-256` windowing (64 frames) vs earlier 16-frame diagnostic if 8 GB permits; report VRAM/throughput.
- Controls: same 400-frame timestamp mapping; full-precompute vs on-demand local window cost; clear gate `>= ~+2-3 pp R@1@0.3` or meaningful Rank-1 reordering at acceptable cost.

**VideoCLIP-XL-v2 (native clip-text retriever test):**
- **C1 primary:** full-clip sliding-window retrieval with native 8-frame sampling at ≤2 pre-registered temporal scales (uniform frame sampling across event/state windows, not just static top-16 bursts); map window scores to frames/intervals; report standalone + one pre-registered dense-L14 fusion vs baseline.
- **C2:** original query + at most one deterministic description-style prompt retaining exact nouns/verbs (no LLM paraphrase grid); check max-length/tokenization.
- **C3:** diagnose temporal ordering cleanly: forward vs reversed vs shuffled bursts and wider motion span; report whether forward beats reversed above CI noise, or document order-insensitivity/near-duplicate-frame limitation.
- Controls: full-precompute cost `11.63×` rt / `3,810 MB` / `2.63 MiB/hr` vs on-demand `5.42 s/q`; matched candidate budget/latency; same gain gate.

These are the last architecture-specific tests; after them conform to §15 mechanism work (M1/M2), not open-ended model tuning. `LAB22_API_KEY`/official `nlq_val` access remains critical path.

---

## Coder Update — `task-1583` Binary Verifier Result + v1 Preprint Lock (2026-12-24)

1. **`runs/nlq/nlq_dev6_vlm_binary.json` (`qwen2.5vl:3b` pointwise `logP(Yes)-logP(No)`, `dev6` `n=89`, `--image-min-tokens 1024`, `4,044.0 MB` VRAM) completed:**
   - Calibration separates GT vs non-GT (`1f`: `-0.1027` vs `-0.4255`, `Yes>No` `0.4657` vs `0.2820`; `3f`: `+0.0729` vs `-0.2383`, `Yes>No` `0.5539` vs `0.3303`).
   - Best Rank-1 point estimate `k16_3f_plus_zl_znorm`: **`0.3596 Hit`** (`+0.0449 [-0.0213, +0.1200]`, disc `10/6`), `0.5955 Any5`, `0.2022 otsu@0.3` (`+0.0112 [-0.0600, +0.0875]`, disc `6/5`), `0.1124 otsu@0.5` — at **`44.161 s` GPU + `2.4532 s` decode = `46.6 s/q`**. `k8_3f_plus_zl_raw` hits `0.2135 otsu@0.3` (`+0.0225 [-0.0235, +0.0824]`). `k16_3f_pure` hurts `otsu@0.5` (`0.0562`, `-0.0562 [-0.0723, -0.0349]`), and `1f` hurts Rank-1 (`k8_1f_pure 0.2247`, `-0.0899 [-0.1413, -0.0333]`).
   - Matches Reply 9's gate: no significant `r1`/`otsu` win at acceptable consumer latency (`~5,300×` slower than `8.80 ms/q` `dense_l14_otsu30`). Reported as a **scoped integration negative** (per Advisor Note 11).

2. **Sequencing decision (PI direction: v1 preprint before 2027-01-01 on TechRxiv):**
   - Committing the clean `research/spore-perception` baseline now (including opt-in `dense_nlq` Chronicle integration + all dense eval scripts).
   - Packaging **v1 preprint** around locked `dense_l14_otsu30` (`heldout24` `n=359`), `VQ2D` (`heldout35` `n=209`), local microbenchmark (`n=22`), and a **strictly scoped recipe-screening table** covering the tested `V-JEPA 2`, `VideoCLIP-XL-v2`, and `Qwen2.5-VL-3B` integration recipes (explicitly noting that Reply 10's deep native `V1/V2` and `C1/C2/C3` evaluations plus **M1** transductive disambiguation and full official `nlq_val` remain **v2 / post-`LAB22_API_KEY` work**, not rejected in principle).
