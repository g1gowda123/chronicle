# SPORE-Zero Strategy: From Edge Systems Baseline to Research Method

**Date:** 2026-12-15  
**Decision owner:** Researcher Agent (for coder acceptance/execution)  
**Scope:** Zero-shot / no-Ego4D-trained-weights temporal grounding on consumer hardware (`8 GB` RTX 4060), primarily Ego4D-NLQ with Ego4D-VQ2D as the second benchmark.  
**Companion paper blueprint:** [SPORE_ZERO_PAPER_PLAN.md](SPORE_ZERO_PAPER_PLAN.md)

> **Status banner (2026-12-15, after Response 5):** Sections 1–7 below are the initial strategy snapshot and are **superseded** where they conflict with §8–§11. In particular: LLM Event-State Program (ESP) decomposition / free-form query paraphrase was **falsified on `dev6`** and is not part of the current method; local `4 fps` boundary refinement was **falsified** (`+1.891 s/q`, `0.2135 -> 0.1461 R@1@0.3`); MediaPipe was dropped globally; the current primary is **dense `PE-Core-L-14-336` (`400` uniform frames, FP16) + zero-decode `adaptive_med_050` boundary decoding**, frozen and running single-shot on `heldout24` (manifest `runs/nlq/nlq_heldout24_dense_l14_freeze.json`). Current paper framing is in [SPORE_ZERO_PAPER_PLAN.md](SPORE_ZERO_PAPER_PLAN.md). Do not cite LTE/RELOCATE/OSGNet numbers as SOTA targets until primary-source/protocol/query-count reconciliation is complete.

---

## 1. Decision: All-In on SPORE-Zero

We commit the main research track to **SPORE-Zero**. The supervised/adapted track (`SPORE-Adapt`: lightweight heads trained on `nlq_train` / `vq_train`) is **deferred as a contingency only**, not part of the paper's primary claims. If zero-shot improvements plateau, the first fallback is **test-time self-supervision on the test clip** (still no Ego4D training); supervised Ego4D training is the last resort and would be reported as a separate, explicitly non-zero-shot system.

### Why SPORE-Zero is the better bet

1. **Stronger, distinct paper identity.** Web-pretrained models + no Ego4D labels/weights + `8 GB` VRAM + compact index (`5.95 MiB/hr` `PE-Core-B-16` embedding index) is a defensible contribution that survives reviewer scrutiny if evaluated on official splits.
2. **Existing assets are already aligned with it:** strict `dev6 -> heldout24` discipline, paired clip-cluster bootstrap, honest negative results (MediaPipe gating, `ObjectCapsule` proposals, free-form `Qwen2.5-VL-3B` contact-sheet readers, naive embedding deltas), and measured end-to-end latency/storage (Mode A vs Mode B, `JPEG q=82` / `WebP q=70` archive).
3. **The current system is a strong baseline but not yet a method.** On `nlq_heldout24` (`n=359`, 24 clips, `3.151 h`) with the `dev6`-selected primary `k5_pe_l14_plus_b16` (cold `.mp4` Mode A `0.696 s/q`, stored JPEG Mode B `0.172 s/q`):
   - `Any-Hit@5 = 0.4095` (`147/359`), `Any-Hit@16 = 0.5961` (`~214/359`)
   - `Rank-1 Hit = 0.2312` (`83/359`)
   - `R@1@0.3 = 0.1170` (`±4s`) / `0.1142` (`vis_otsu`)
   - `R@1@0.5 = 0.0362` (`±4s`) / `0.0557` (`vis_otsu`)
4. **Reference bar (verify protocol before head-to-head):** the current paper's related-work table lists **LTE** (`arXiv:2609.04802`, NeurIPS 2026) as zero-shot Ego4D-NLQ (`@0.3`) at **`28.75% R@1 / 55.10% R@5`** in `0.43 s/q` on 24 h SMB, using object-centric linguistic motion phases + sparse 3D anchors + octree pruning. SPORE's `0.1170 R@1@0.3` is roughly a **2.45× gap**; this is an architecture/method gap, not a prompt-tuning gap. Before quoting LTE's numbers in a SOTA table, verify exact split, clip count, metric definition, compute, and whether "zero-shot" means no Ego4D training (vs. trained trajectory modules on other data).
5. **SOTA must be measured on the official benchmark, not `heldout24`.** `nlq_heldout24` is 24 clips / 359 queries (`~8%` of `nlq_val`'s 303 videos / 415 clips / 4,554 queries). A SOTA claim requires the full official Ego4D-NLQ val split and/or official test server (with `dev6`-tuned settings disclosed), and similarly full/official VQ2D evaluation. Local data/disk feasibility must be resolved early (currently `80` MP4 clips on disk: `30` NLQ val, `50` VQ2D val; `0` `nlq_train` clips; `~164 GiB` free on `/home`).

---

## 2. Diagnosis: Three Ceilings, Not One

The dominant failure axes on Ego4D-NLQ:

| Ceiling | Evidence | What it demands |
|---|---|---|
| **C1. Coverage / representation recall** | Even with `PE-Core-B-16`, `Any-Hit@16 = 0.5961`; 40% of queries have no correct top-16 candidate among 400 uniform frames. Frame spacing is `~1.18 s` average (`472.6 s` mean clip / `400` frames) vs GT median duration `3.58 s`. | Better retrieval/representation and/or denser/query-adaptive candidate expansion; video/state-aware features; higher-recall indexing. |
| **C2. Ranking / state-order ambiguity** | `Any-Hit@5 = 0.4095` vs `Rank-1 Hit = 0.2312`: `64/147` top-5 hits are misranked (`17.8 pp` pure reorder headroom). Largest templates: temporal before/after/first/last (`n=84`), "where did I put" (`n=51`), "what did I put in" (`n=26`), pick/take (`n=70`), how-many (`n=38`). Misses are far in time (median `~109 s` displacement) = wrong occurrence/state. | Query semantics + event-state decomposition, temporal logic constraints, hand-object/state-change evidence, multi-occurrence resolution. |
| **C3. Boundary / localization** | `Rank-1 Hit = 0.2312` (anchor inside GT) but `R@1@0.3 = 0.1170` and `R@1@0.5 = 0.0557`: over half of correctly anchored queries fail `@0.3` due to fixed `±4 s` intervals / `vis_otsu` limitations. | Learned/training-free boundary decoding, multi-scale proposals, local dense refinement around top candidates, event-boundary cues. |

And the methodological issues:
- **Static single-frame embeddings** cannot distinguish pre-state / action / post-state well.
- **Free-form VLM contact-sheet reading** is falsified on `heldout24` (`Qwen2.5-VL-3B` `r2fb` `0.1504` Point-Hit vs zero-VLM Rank-1 `0.1699`; `0.0864` vs `0.0808` `R@1@0.3`; `1.54 s/q`). VLM use must be re-scoped as a focused evidence channel, not the selector.
- **Hard gating** (MediaPipe/affine, `ObjectCapsule` proposals) tied or lost to equal-budget uniform sampling; no reason to revisit gating.
- **Naive frame-embedding deltas** among hit/non-hit top-5 candidates are weak (`delta_prev` AUC `0.434`, `local_contrast` `0.464`, `delta_x_score` `0.452`, raw cosine `0.573`); motion needs a real video/state representation.

### Diagnostic questions to answer immediately (Phase 0)

1. **Oracle ceilings on cached 400-frame `PE-Core` features:** compute `Any-Hit@k` across all `k=1..400` (or sampled k points), rank distribution of GT-overlapping frames, fraction of GT intervals containing ≥1 sampled frame, and best achievable IoU from perfect anchors with fixed `±4 s` vs oracle boundaries. This separates embedding/ranking failure from sampling/boundary failure.
2. **Dense stronger encoder feasibility:** benchmark dense `PE-Core-L-14-336` indexing on `dev6`/cache: encode latency, VRAM with text encoder + embeddings, storage `MiB/hr`, and `Any-Hit@k`/Rank-1 gains over `B-16`. (Earlier `L-14-336` candidate rerank costs `30.08 ms/cand`, `2.50 GiB` VRAM; determine whether full 400-frame/clip encode is feasible at ingest/query.)
3. **Label-free temporal structure signal:** estimate offline feasibility/throughput/storage of `V-JEPA 2 / 2.1` or equivalent web-pretrained video features (`300M ViT-L`, `~0.6 GB` FP16) on `dev6` clips; check whether feature change/clustering aligns with GT event boundaries/locations without any Ego4D-trained head.
4. **Hand-object primitive signal:** check whether MediaPipe hand trajectories + simple interaction events (reach/grasp/release) exist in `nlq_dev6` clips and correlate with query types (`pick/take`, `put`, `open`, hand-manipulation queries) as additive evidence.

---

## 3. The Research Method: **Event-State Program Grounding**

### 3.1 Thesis

> NLQ is not “find the frame that looks most like the sentence.” It is “find the temporal segment(s) where the video’s object/hand/state trajectory satisfies the event-state program expressed by the query.”

This formulation yields a genuine paper method and directly attacks C1–C3 while staying zero-shot/training-free wrt Ego4D.

### 3.2 Architecture Components

#### A. Query → Event-State Program (ESP)
Use a local web-pretrained LLM (`qwen2.5:1.5b` or `7b-instruct`; compare cost/quality on `dev6`, no Ego4D-trained LLM weights) at temperature 0 with a compact deterministic schema:
- `target_role ∈ {pre_state, post_state, transition, occurrence, other}` — for "where was X **before** I picked it up?", the answer-bearing interval is the **pre-state**, not the pickup event.
- state descriptions `qa`, `qb` / `before_desc`, `after_desc`; object/attribute/place predicates (GranAlign/AWS-style).
- temporal logic operators: `before`, `after`, `while`, `first`, `last`, `count`, `until`, negation/absence; ordering constraints between sub-events.
- fallback flag when parsing fails or query is non-state (e.g., open-ended "what did I do...").
- output confidence/parse status; cache decomposition vectors/text per query.

**Research novelty vs P2S/GranAlign/AWS:** generalize binary start/end states into a typed temporal-logic program with answer-state role and cardinality/order constraints; this is not just prompt ensembling.

#### B. Video → Label-Free Evidence Graph
Channels accumulate additive evidence curves over frames/windows; no hard gating:
1. **State-text similarity channels:** `PE-Core-B-16` (cached) and dense `PE-Core-L-14-336` (if feasible) cosine for original query, `qa`/`qb`, attribute sub-queries; optional z-normalization per clip/query and temporal window aggregation.
2. **Hand-object interaction primitives:** MediaPipe hand landmarks/object tracks → event primitives (approach, grasp, release, transport, open/close) used as *additive* evidence, never as a gate. Map query verbs/states to primitive templates via LLM.
3. **Label-free temporal structure (video foundation):** web-pretrained video features (`V-JEPA 2 / 2.1` if available/licensed; verify no Ego4D-trained probe/SAE is used) for event-boundary/change-point detection, state clustering, and segment proposals. The video features need **not** be text-aligned; they supply temporal segmentation/structure while text-state channels rank segments.
4. **Object presence/state timelines:** optional open-vocab detector/patch timeline (e.g., YOLO-World/OWL-ViT/GroundingDINO embeddings) as additive evidence if cache cost is acceptable.
5. **Query expansion / response-track re-iteration:** after a first candidate occurrence is decoded, extract its visual region/frame embedding (DINOv2/PE-Core crop) and use it to expand/re-search for other occurrences (RELOCATE-style), useful for repeated events, `first`/`last`/`count`, and state persistence. Also directly bridges to VQ2D.
6. **Focused VLM state verifier (optional slow path):** binary/focused questions on single candidate frames or before/after pairs (e.g., "Is the mug on the table without a hand holding it?") from ESP; evaluated only if it beats zero-VLM at matched latency on `dev6`. Do not revive contact-sheet free-form timestamp reading.

#### C. Program-Constrained Temporal Decoding + Boundary Refinement
- Formalize a frame/segment score `s(t | P)` from weighted evidence channels, with constraints `C` from the ESP.
- Decode optimal interval(s) via DP / weighted finite-state decoding over 400 frames (and/or multi-scale segments):
  - `maximize ∑_{t=s..e} s(t | P) - λ_len/(e-s+1) - λ_boundary * boundary_cost` subject to program constraints;
  - support pre/post-state target selection, before/after ordering between two event predicates (compose pair proposals), first/last selection, count threshold, and negation constraints;
  - multi-scale windows for long events (`GT` durations vary; median `3.58 s`, mean `9.69 s`).
- **Local dense boundary refinement:** decode dense frames (e.g., `5–10 fps`) only in a local window around top candidates, using text-state curves and/or video-foundation change points; output final start/end. Measure added decode/encode latency and bytes.
- **Test-time, per-clip self-supervision (still zero-shot):** graph diffusion/label propagation over frames using visual + temporal edges, clip-specific z-calibration/EM, pseudo-label contrastive filtering; no GT and no Ego4D training. Treat as an optional component with ablation.

### 3.3 Wild Bets (ranked by upside × feasibility)

| Bet | Idea | Why it could be big | Main risk / check |
|---|---|---|---|
| **W1** | **Event-State Program Grounding** (ESP + constraint decoder + boundary refinement) | Unifies state order, temporal logic, and boundaries; turns a benchmark system into a method paper; plausible large gains on `before/after`, `first/last`, `put/take`, `how many`. | LLM parse errors; predicates too weak if only static text sim; needs careful fallbacks and dev6 gates. |
| **W2** | **Video foundation as label-free temporal segmenter** (`V-JEPA 2/2.1` features, no text alignment) | Solves C3 and gives event proposal/state clusters without Ego4D labels; orthogonal to `PE-Core` semantics. | Throughput on 8 GB; feature quality on egocentric clips; needs evidence it aligns with event boundaries. |
| **W3** | **Hand-object primitives as zero-shot state sensor** (additive, not gating) | ~41% Ego4D NLQ queries involve hand-object manipulation (CVPRW 2026); grasp/release/place directly encodes state transitions that static frames miss. | MediaPipe noise/occlusion; mapping verbs to primitives; must show additive gain over strong baseline. |
| **W4** | **Response-track query expansion / re-iteration** (from VQ2D/RELOCATE to NLQ) | Handles repeated/first/last occurrences and object state persistence; could lift `Any-Hit@5/@16` and count queries; shared code with VQ2D. | Needs reliable candidate crop/region embedding; extra search pass latency; avoid self-reinforcing false first hit. |
| **W5** | **3D/contact-point spatial anchors** (monocular depth + hand-object contact tracking) | Approximates LTE's spatial trajectory advantage ("where did I put X") without 3D sensors/Ego4D training; could be a distinctive paper section. | Hard engineering on 8 GB; monocular depth/scale issues; may be a stretch beyond first SOTA push. |
| **W6** | **Focused VLM binary verifier** on candidate frames/pairs | Uses VLM where it is strongest (state verification) instead of free-form timestamp selection; small query budget per candidate. | `1.5 s/q` latency; must beat zero-VLM on dev6; risk of same reader failures. |
| **W7** | **Test-time self-supervised clip adaptation / graph diffusion** | Zero-shot legitimate; exploits query-clip structure and can squeeze extra gains without labels. | Fragile/extra compute; must remain deterministic and leak-free; gain over simpler z-norm/decoder. |

**Explicit non-goals / falsified directions:** hard MediaPipe/affine gating; `ObjectCapsule` proposal reliance; free-form 3B VLM contact-sheet timestamp selection; naive embedding-delta motion heuristics; Ego4D-trained LLM weights; Ego4D-trained probes/SAEs in SPORE-Zero.

---

## 4. Experiment Ladder, Gates, and Targets

All hyperparameters/configs are frozen on `nlq_dev6` (`n=89`), then **one** single-shot `nlq_heldout24` (`n=359`) run for the locked release. Final paper numbers require full official val and/or test server.

| Phase | Work | Deliverable / Gate | Kill / Pivot Criterion |
|---|---|---|---|
| **Phase 0** (1–3 days) | Finish locked P1/P2 `dev6` readout; ceiling diagnostics on cached features; dense `PE-Core-L-14-336` feasibility; V-JEPA/hand micro-feasibility. | `runs/nlq/ceiling_analysis.json`; dense-L14 cost/recall; P1 dev6 table (with `orig+window` control). | If oracle `Any-Hit@k` plateaus low or dense L14 adds ~0 gain, pivot to sampling/video foundation representation. Timebox P1; do not run heldout yet. |
| **Phase 1** (1–2 weeks) | Build ESP parser + evidence channels from cached PE-Core + constraint DP decoder + boundary refinement on `dev6`. | `dev6` improvement over primary: target `R@1@0.3 ≥ 0.20` (from `0.1348` dev6 level) and `Any-Hit@5` up ≥ +5 pp at matched budget/latency; report template breakdown. | If `< +2–3 pp` after decoder+ESP, diagnose ceiling; do not run heldout; try W2/W3/W4 or representation upgrade. |
| **Phase 2** (2–4 weeks) | Add evidence channels sequentially on `dev6`: W2 V-JEPA temporal structure, W3 hand-object primitives, W4 query expansion, dense encoder, optional W6 VLM verifier; top-1 config locked. | `dev6 R@1@0.3 ≥ 0.24–0.26`, `R@1@0.5 ≥ 0.09–0.10`, `Any-Hit@5 ≥ 0.50`, with latency/storage tables. Then single-shot `heldout24`. | If a channel adds no dev6 gain vs its cost/VRAM, drop it; keep ablation negative results. |
| **Phase 3** (2–4 weeks) | Scale to official Ego4D-NLQ val (`303` videos / `415` clips / `4,554` queries) and/or test server; verify baseline protocols (LTE/P2S/GranAlign); VQ2D `dev15 -> heldout35` routing-first no-SAM expansion + optional SAM2.1 local pilot; paper writing. | Official NLQ + VQ2D tables with paired CIs and efficiency Pareto; full rows/artifacts; camera-ready paper draft. | If full val data cannot fit/be obtained, report pre-registered large subset clearly as subset; no SOTA claim without official protocol. |

### Reference targets (research goals, not guarantees)
- **Current (SPORE-Zero baseline, primary `k5_pe_l14_plus_b16`, `heldout24`):** `R@1@0.3 = 0.1170`, `R@1@0.5 = 0.0557`, `Rank-1 Hit = 0.2312`, `Any-Hit@5 = 0.4095`, `Any-Hit@16 = 0.5961`; Mode B `0.172 s/q`, index `5.95 MiB/hr` FP16 `B-16`.
- **SOTA zero-shot reference to verify/beat:** LTE `28.75% R@1@0.3 / 55.10% R@5` (per current draft table; confirm protocol/split). On VQ2D, RELOCATE training-free `0.41 tAP@0.25 / 58.0% Success` (full `vq_val`), supervised VQLoC `0.31 tAP@0.25`; current SPORE `0.0971 tAP@0.25` (`heldout35`).
- **Paper acceptance threshold:** honest SOTA or competitive zero-shot claims on official split + strong ablations + efficiency Pareto. A `heldout24`-only result is a prototype, not a SOTA paper.

---

## 5. Evaluation & Research Hygiene Rules

1. **Zero-shot definition:** no training/fine-tuning on Ego4D data, no Ego4D-trained probes/SAEs/adapters; web-pretrained backbones (OpenCLIP, PE-Core, DINOv2, SigLIP2, V-JEPA 2/2.1, Qwen2.5) and deterministic/test-time self-supervised methods are allowed; document model weights/licenses and pretraining corpora caveats. If any value is produced by a model trained on Ego4D, it moves to a separate supervised table.
2. **Split discipline:** `dev6` is exhausted for design; keep `heldout24` single-shot for the locked method. For final SOTA, use full official val with disclosed dev6 tuning and/or official test server; never tune on `heldout24`/`heldout35`. Each new arm gets a pre-registered config hash/timestamp and per-query rows.
3. **Metrics:** official Ego4D NLQ `R@1@0.3`, `R@1@0.5`, `R@5@0.3`, `R@5@0.5` (plus retrieval diagnostics `Any-Hit@k`, `Rank-1 Hit`, `tIoU` breakdown); VQ2D `tAP@0.25`, `stAP@0.25`, `Recovery@0.50`, `Success`, efficiency. Paired clip-cluster bootstrap (`B=10,000`, discordant counts). Report latency (`s/q`) and storage (`MiB/hr`) with Mode A/B distinction and cold/warm model notes.
4. **Matched-budget baselines:** every Stage-2/pool-expansion change must compare against equal-candidate `k=8`/`k=16` (`k8_plus_b16` `0.4429 Any-Hit@5`, `0.2446 s/q`; `k16` etc.) and equal end-to-end latency; label FP16-cache vs FP32 and frame source (`MP4` vs JPEG/WebP archive) explicitly.
5. **Artifact persistence:** save per-query rows (`clip_uid`, `query_id`, flags, selected indices/timestamps), provenance script hashes/commits, decomposition caches, timing/VRAM, and bootstrap CIs for every claimed comparison.

---

## 6. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Zero-shot method cannot close 2.5× gap to LTE on full val | Start official-val data feasibility now; run ceiling/oracle diagnostics; prioritize representation + boundary decoder over prompt tuning; be ready to define a narrower, honest contribution (efficiency Pareto + method) if full SOTA is not reached. |
| Full Ego4D-NLQ data too large/slow to download/evaluate | Check annotation clip durations and available clips early; if full 415 clips exceed disk/time, use official test server or pre-registered large subset; state scope explicitly. |
| Dense `PE-Core-L-14-336` exceeds ingest/latency budget or `8 GB` with LLM co-residency | Benchmark VRAM/latency first; keep `B-16` index + selective L14 reranking as fallback; consider `FP16` embeddings/quantization; avoid simultaneous LLM+L14 if tight. |
| V-JEPA / video foundation integration too slow or unhelpful | Benchmark offline feature extraction on `dev6` first; use only for boundary/segmentation cues; drop if < ~2 pp gain at 2× cost. |
| LLM decomposition errors / prompt overfitting on `dev6` | Deterministic schema, parse-confidence fallback, keep original-query base score, template-stratified error analysis, cap variants; no heldout tuning. |
| VLM verifier repeats contact-sheet failure | Evaluate only as optional single-frame/pair verifier on `dev6`, require matched-latency win over zero-VLM before integrating. |
| `PE-Core` license/commercial-use constraints | Document research-license use; consider `SigLIP2`/open alternatives as backup; do not promise commercial deployment without license check. |

---

## 7. Immediate Next Checklist for Coder

1. Finish the locked P1/P2 `dev6` readout already in progress (with `orig+window` control, matched-budget k8/k16 comparisons, parse/role logs, latency/VRAM); do **not** run `heldout24` yet.
2. Emit Phase 0 artifacts: ceiling analysis over cached `400`-frame `PE-Core` features (`Any-Hit@k` k up to 400, GT coverage, oracle boundary/interval curves) and dense `PE-Core-L-14-336` cost/storage/recall on `dev6`.
3. Prototype on `dev6` (small, isolated): ESP parser output for the 89 dev queries (parse success/role distribution); hand-primitive extraction feasibility on the same clips; V-JEPA offline feature extraction benchmark (install/weights/license check if feasible).
4. Implement a minimal **program-constrained decoder** prototype (without waiting for all evidence channels) and compare against `orig+window` and `k8_plus_b16` on `dev6`. Lock the Phase-1 configuration before any `heldout24` run.
5. Parallel VQ2D: continue the `dev15` no-SAM multicrop/query-expansion routing analysis; keep `heldout35` untouched until a locked config is ready.
6. Report back in `docs/research/RESEARCHER_DIALOGUE.md` with artifact paths, dev6 deltas/CIs/rows, and a decision on which evidence channels to fund next.

---

## 8. Update 2026-12-15 — P1/P2 `dev6` Readout, VQ2D Tiny-Object Diagnosis & Re-Prioritized Next Steps

### What changed after the locked `dev6` P1/P2 readout (`n=89`)
- **LLM decomposition P1/P2 is dropped under the pre-specified kill criterion.** `qwen2.5:1.5b` (`0.3489 s/q` warm, `1242 MB` VRAM) moved Rank-1 Hit `0/89` vs `base_k5_plus_b16`; `qwen2.5:7b-instruct` (`1.182 s/q` warm, `4668 MB` VRAM; cannot co-reside with `PE-Core-L-14-336` on 8 GB) moved `+1/89` (`0.2697` Rank-1 Hit). On `union8`, `7b` raised `Any-Hit@5` `0.5169 -> 0.5618` (`+4/89`) but Rank-1 stayed `0.2584` at >`1.36 s/q`.
- **Zero-LLM `p1_rule_asym_k5` tied/beat LLM arms on dev6 interval metrics** (`0.1461` `otsu@0.3`, `0.1236` `otsu@0.5` vs `base_k5_plus_b16` `0.1348` / `0.1124`) at `0 ms`/`0 MB`; however this is `+1/89` (within noise). **Do not spend single-shot `heldout24` on rule_asym/fusion weights alone**; fold the deterministic asymmetric-window rule into the Phase-1 ESP/decoder ablation.
- **Key semantic lesson for ESP:** LLM free-text decomposition injected generic placeholder nouns (`"container"`, `"item"`, `"someone"`), diluting `PE-Core` cosine similarity against exact user nouns. ESP must be **span-grounded / deterministic-first**: preserve the original query as the visual embedding anchor; parse roles/temporal operators/attributes from query spans; never rewrite object nouns into generic placeholders. LLM use is optional and must be constraint-only/validated, not free paraphrase.

### VQ2D `dev15` deep miss split
- Of `52/93` routing misses (`t_iou = 0`), `59.6%` (`31/52`) have GT object area `<1%` of the 1080p frame (median `0.732%`), median GT length `2.00 s`, median nearest temporal miss `29.60 s`. On `224x224` DINOv2 (`16x16` patches), those objects occupy only `~1-2` patch tokens.
- This justifies a **bounded training-free VQ2D branch on `dev15` only**: higher-resolution / `2x2`-tiled DINOv2 patch matching, query-crop upscaling/multi-crop, background-token filtering, RELOCATE-style query expansion/re-iteration — **still zero `sam2`**, at matched compute/storage. Keep `heldout35` locked until a clear `dev15` gain and a pre-registered config.

### Re-prioritized next steps (answer to coder's question)
1. **Finish Mode B NVMe repair artifact** (paper hygiene), then run Phase 0 NLQ ceiling diagnostics + dense `PE-Core-L-14-336` feasibility (cheap, read-only on cached features/GPU benchmark).
2. **Main NLQ thesis bet (option c):** web-pretrained **video-native temporal evidence** scoped strictly to static-frame failure modes — `V-JEPA 2/2.1` or accessible web-pretrained video-text/window features as **label-free temporal structure/boundary/state evidence** (no Ego4D-trained probes/SAEs; not naive optical flow/embedding deltas), combined with span-grounded deterministic ESP operators and a **program-constrained boundary decoder** (replace fixed `±4 s`/Otsu). Gate on `dev6 R@1@0.3` and recall before any heldout run.
3. **Parallel bounded VQ2D branch (option a):** tiled/high-res/multi-crop DINOv2 routing + query expansion on `dev15`, zero SAM2; only promote to `heldout35` after locked dev15 gain. Successful region/crop/query-expansion machinery feeds NLQ W4.
4. **Option b rejected as standalone:** no `heldout24` run for rule_asym/fusion-weight; incorporate rule_asym as a component in the Phase-1 decoder ablation only.

The full strategy above remains in force with this update; Phase 1/2 targets may shift once Phase 0 ceiling numbers and dense-L14 results arrive.

---

## 9. Update 2026-12-15 (after Response 3 Phase-0 Ceiling Diagnostics) — Bottleneck Re-Ranking & LTE Protocol Verification

### Revised bottleneck ordering
Verified `runs/nlq/ceiling_analysis_dev6.json` (`n=89`):
- `sampled_400f_covers_gt_exact = 0.9888`, `sampled_400f_covers_gt_tol15 = 1.0000`
- `nms_any_hit_k`: `k=1: 0.1910`, `k=5: 0.5169`, `k=8: 0.6067`, `k=16: 0.7416`, `k=32: 0.7640`, `k=64: 0.8876`, `k=128: 0.9888`, `k=256: 1.0000`
- Oracle-anchor intervals: fixed `±4 s` `R@0.3=0.5730 / R@0.5=0.4157`; `vis_otsu` `0.7640 / 0.5393`.

**Primary bottleneck is candidate ranking/prioritization (C2) on `dev6`, not sampling coverage there.** `400` uniform frames already cover `98.9%` of dev6 GT moments exactly (`100%` within `±1.5 s`), and the ranking curve stays high at `k=16..128`. This ceiling claim is `dev6`-scoped: heldout24's ceiling is untested until the frozen dense-L14 heldout run completes, and old-pipeline `Any-Hit@16` was lower there (`0.5961`), so ranking may be harder on unseen clips. Phase 1 should prioritize **stronger dense visual representations / multi-frame evidence for ranking**; boundary decoding is second and can start with a cheap **multi-scale un-capped continuity interval + local dense (4–5 fps) refinement around Top-1** instead of a heavy 8-channel DP decoder. Note heldout24 `Any-Hit@16=0.5961` is lower than dev6 `0.7416`, so do not assume dev6 ranking saturation transfers to official val.

### Method stack adjustments (lean, evidence-first)
- **Drop** LLM `Qa/Qb`/attribute text rewriting as Contribution 1 and remove free-form LLM paraphrase from the main method. Keep deterministic zero-LLM temporal constraint rules (`before`/`after`/`first`/`last`/`count`) from query spans.
- **Drop W3 globally:** never reintroduce MediaPipe across ingest (it destroys the `29.55×` real-time compact-index edge).
- **Defer** W5 (3D/depth), W6 (VLM verifier), W7 (graph diffusion) until dense-L14 / V-JEPA temporal representation gains are measured.
- **Test next on `dev6`:** dense `400`-frame `PE-Core-L-14-336` index (ranking metrics, encode latency/VRAM/`MiB/hr`), `V-JEPA 2` feasibility as label-free temporal evidence, and `vis_otsu` multi-scale/un-capped boundary check. Keep whichever components produce vetted `dev6` gains; revise paper Contribution 1 only after these results.
- **`vis_otsu` failure diagnosis:** `17/89 -> 9/89` on dev6 hit cases; `3/17` hits are within the `±1.5 s` edge buffer outside GT; misses include hardcoded `max_half_s=18.0` / `local_window_s=30.0` cap on long events (GT mean width `23.78 s` vs `vis_otsu` `11.06 s`). Test one pre-registered multi-scale un-capped variant + local dense refinement on dev6; track width distribution and short/long event tradeoffs.
- Official `nlq_val` data size estimated `~27.5 GiB` (`415` clips × `~68 MiB/clip`), fits `164 GiB` free; plan full-val ingestion after baseline hygiene (Mode B NVMe repair + Advisor Note 5) is settled.

### LTE protocol verification (fetched arXiv:2609.04802v3 HTML)
- **Ego4D NLQ validation set (`Table 1`):** reports `5,462` queries over `303` validation videos; IoU=0.3 `R@1/R@5 = 28.75 / 55.10`; IoU=0.5 `20.31 / 42.63`; labeled strongest zero-shot result. Table comparisons: supervised EgoVLPv2 `12.95/23.80`, GroundNLQ `27.20/54.42`, EgoVideo `28.65/53.30`, OSGNet `32.56/59.82`; zero-shot VideoAgent `17.39/33.05`.
- **Ego4D VQ2D (Table 2):** LTE `stAP=0.36, tAP=0.43, Success=59.5%, Recovery=51.2%` vs RELOCATE `0.33/0.41/58.0/50.5`; supervised VQLoC `0.22/0.31/55.9/47.1`.
- **Protocol discrepancy to resolve / citation caveat:** local `nlq_val.json` has **`4,554` total / `4,552` non-empty queries** (`303` videos / `415` clips) vs LTE's stated `5,462` queries over `303` validation videos. The numbers above were read verbatim from arXiv v3 HTML on 2026-12-15, but the annotation/eval protocol, "zero-shot" definition (no explicit Ego4D-training statement in the fetched text), and query count are unresolved; its appendix uses an 80 GB A800 with SAM3 + ViPE 3D reconstruction + Qwen3-VL-8B captioning + Qwen3-8B query parsing + Whisper + octree. **Do not call LTE "the reference zero-shot SOTA bar" or use its VQ2D numbers as targets until reconciled**; cite it as a reported concurrent system with different memory/compute assumptions. Likewise reconcile OSGNet `32.56` cited in LTE's Table 1 against OSGNet's primary paper (`~31.63` previously seen) before citing either.

**Paper-plan edits deferred until dense-L14 + V-JEPA 2 feasibility settle** (per Response 3); this section supersedes conflicting ESP-LLM/8-channel-DP details temporarily.

---

## 10. Update 2026-12-15 (Response 4) — Dense `PE-Core-L-14-336` Is a Clear Phase-0 Win; Lock v4 First, V-JEPA After

Verified from Response 4 and `runs/nlq/nlq_dev6_dense_l14.json`:
- **Dense 400-frame `PE-Core-L-14-336` (`1024-D`)** on `nlq_dev6` (`n=89`): `Rank-1 Hit = 0.3146` (vs `0.1910` B16 / `0.2584` prior Stage-2 primary), `Any-Hit@5 = 0.5955` (vs `0.5169`), `Any-Hit@16 = 0.7865` (`0.7416`), `Any-Hit@32 = 0.8539` (`0.7640`), `R@1@0.3 = 0.1573 / 0.1910` (`±4s / otsu lw30 mh18`), `R@1@0.5 = 0.1124`.
- **Cost:** `5.86 MiB/hr` FP16 raw embeddings (same `2 KiB/frame` embedding bytes as B16 at same 400 frames — but note the encoder itself is heavier: `3,465 MB` peak VRAM and `18.09×` total real-time vs `29.55×` for B16; do not imply same compute cost), `18.09×` real-time total decode+encode (`39.37×` encode-only), `3,465 MB` peak VRAM, no archive/MP4 seek needed for retrieval. Un-capped `vis_otsu (lw=90, mh=60)` raises dev6 `R@1@0.3` to `0.2135` but widens boxes (`w_med 14.43 s`) and trims `R@1@0.5` to `0.1011`.
- **Decision:** lock **v4 = Dense `PE-Core-L-14-336` + text-gated multi-scale `vis_otsu` + local dense Top-1 boundary refinement** on `dev6`, then single-shot `heldout24`. Do **not** let V-JEPA derivation delay this clean result; `vjepa2-vitl-fpc64-256` encoder-only (`1.24 GB`, MIT) may be downloaded in background but is benchmarked on `dev6` only after v4 is locked.
- **Guardrails:** keep fusion variants (`l14_plus_b16`) secondary unless a single pre-registered dev6 config beats pure L14 at matched latency; don't blind-widen `lw` to 90 (gate expansion by query-text relevance; track width distributions and short/long events); measure local 4–5 fps refinement latency/bytes (Mode A/B separately) and actual `<10 ms` retrieval end-to-end; report full official metric vector including `R@5@0.3/0.5` and all CIs/rows.
- If `heldout24` confirms generalization, next major milestone is full official `nlq_val` download + ingestion (`~27.5 GiB` clips, `~3.1 h` decode+encode at `18.1×` rt, `~0.33 GiB` FP16 index) and official evaluation, while keeping `heldout24` single-shot. `nlq_val.json` is v2.0 (`4,554` total / `4,552` non-empty queries); reconcile with LTE's stated `5,462` queries before any head-to-head claim.

---

## 11. Update 2026-12-15 (after Response 5) — Approve Single-Shot `heldout24` Lock of `dense_l14_fp16 + adaptive_med_050`

Verified from Response 5 artifacts (`runs/nlq/nlq_dev6_dense_boundary.json`, static fusion sweep, `Hit -> otsu` split):
- **Local `4 fps` boundary refinement falsified on `dev6`:** `+1.891 s/q` extra latency and worse `R@1@0.3` (`0.1910 -> 0.1461` standalone; `adaptive_med_050 0.2135 -> 0.1461`) and no `R@1@0.5` gain. Drop it from the main method; keep as a documented negative result.
- **Zero-decode `adaptive_med_050` wins on `dev6`:** `R@1@0.3 = 0.2135`, `R@1@0.5 = 0.1236`, `w_med = 10.83 s`, `w_mean = 15.63 s`, no extra frame decode/latency. It expands beyond `±18 s` up to `±60 s` on a side only when `median(smoothed_z) >= 0.50 * z_peak`, preserving `@0.5` better than blind `lw=90, mh=60` (`0.2135 / 0.1011`).
- **Stage-2 fusion grid is dominated by pure dense L14:** best sparse fusion is `k=8, w_b16=0.25` at `0.2809 Hit / 0.1573 otsu30@0.3`, below single-encoder dense L14 (`0.3146 Hit / 0.2135 adapt50@0.3`) at identical index size and `15–70×` faster query. Keep fusion out of the primary method.
- **Boundary head split on `dense_l14` (`28/89` `r1_hit`):** `5/28` are `±1.5 s` edge hits; of `23` strictly inside GT, `16/23` already pass `otsu30@0.3`, `4/23` fail too-narrow long GT (adaptive_med_050 recovers `+2` net), `3/23` fail too-wide short GT.

**Decision:** proceed with **Option A first**: freeze `dense_l14_fp16` (`400` uniform frames, `PE-Core-L-14-336`, FP16, `18.09×` rt total, `5.86 MiB/hr` = `2 KiB/frame`, `3,465 MB` peak VRAM, `<10 ms/q` retrieval) + `adaptive_med_050` as the `dev6`-selected primary and run **one** single-shot `nlq_heldout24` evaluation (`n=359`) with exact paired comparators (`vis_otsu_30_18`, fixed `±4 s`, prior `k5_pe_l14_plus_b16`), full metric vector (`Rank-1 Hit`, `Any-Hit@1/5/16/32`, `R@1/R@5` at `@0.3/@0.5`), width distributions, per-query rows, `B=10,000` clip-cluster bootstrap CIs/discordant counts, ceiling diagnostics, and separate ingest/retrieval/refinement latency and bytes. Freeze and hash the config/script before the run; do not tune on `heldout24`; do not run V-JEPA GPU work concurrently so timings are clean.

**V-JEPA 2 (`Option B`)** remains a Phase-2 probe on `dev6` **after** the heldout lock: the `1.21 GiB` MIT encoder-only safetensors may download when convenient (avoid sharing GPU during the timing run), but no integration/selection before `heldout24` completes. If `heldout24` confirms dense-L14 transfer, start full official `nlq_val` download + dense-L14 ingestion/eval and keep the single-shot/test-server discipline; if transfer is weak, revisit the next method bet on `dev6` rather than touching `heldout24` again.

---

## 12. Update 2026-12-15 (after Response 6) — Frozen `heldout24` Dense-L14 Readout: Phase-1a Milestone Locked, `adaptive_med_050` Rejected, Ranking-First Next

Verified frozen single-shot artifact `runs/nlq/nlq_heldout24_dense_l14.json` (`24` clips, `359` queries, `11,343.2 s`, script hash `48b713690e359219`, freeze file `nlq_heldout24_dense_l14_freeze.json`):
- **Locked Phase-1a primary: `dense_l14_fp16 + vis_otsu_30_18` (`dense_l14_otsu30`)**. Pre-registered `adaptive_med_050` lost slightly to the simpler rule (`0.1309` vs `0.1337 R@1@0.3`, `0.0780` vs `0.0808 R@1@0.5`, paired deltas all CIs crossing zero) and is **rejected** per the pre-registered simplification rule.
- **Heldout24 subset metrics (24 clips / 359 queries, not full val, not SOTA):**
  - `Rank-1 Hit = 0.2284`, `Any-Hit@5 = 0.4763` (`@8 0.5571`, `@16 0.6713`, `@32 0.7382`, `@64 0.8635`), `R@1@0.3 = 0.1337` (`±4s 0.1365`), `R@1@0.5 = 0.0808` (`±4s 0.0669`), `R@5@0.3 = 0.2674`, `R@5@0.5 = 0.1504`.
  - **vs Stage-2 `k5_pe_l14_plus_b16`:** `Any-Hit@5 +6.69 pp [+1.36, +12.26]`, `R@1@0.5 +2.51 pp [+0.28, +5.06]`, `R@1@0.3 +1.95 pp [-1.18, +5.46]` (ns), `Rank-1 Hit -0.28 pp [-5.00, +4.71]` (tied) — large query/storage simplification (`5.95 MiB/hr` raw FP16, no archive/MP4 seek) and significant coverage/`@0.5` gain, not a top-1 accuracy leap.
  - **Cost:** `17.93×` rt total ingest (`340.07 s` decode + `292.73 s` encode), `38.75×` encode-only, `3,465.2 MB` peak VRAM, `8.80 ms/q` warm (`6.14 ms` text encode + `2.66 ms` CPU curve/NMS/Otsu), `0` JPEGs, `0` MP4 seeks at retrieval.
- **Heldout ceiling diagnostics (`n=359`):** `400` frames cover GT exact `0.9610` / `±1.5 s 1.0000`; oracle-anchor `otsu30` `R@0.3 = 0.7131 / R@0.5 = 0.4903`. `Rank-1 Hit 0.2284` vs `Any-Hit@16 0.6713` / `Any-Hit@32 0.7382` → **ranking/state-order re-selection remains the dominant headroom (+44 to +51 pp)**; boundary decoding is secondary.

**Next: ranking-first zero-shot method work + official-scale preparation.**
1. **No more `dev6` boundary-heuristic sweeps**; `heldout24` is spent and must not be used for further selection/retuning. `dense_l14_otsu30` is frozen Phase-1a.
2. **`V-JEPA 2` (`facebook/vjepa2-vitl-fpc64-256`, encoder-only MIT, `1.21 GiB`) `dev6` Stage-2 feasibility** as additive **ranking/state-order** evidence over dense-L14 top-16/32/64 candidates (and temporal structure/boundary secondary), **no Ego4D-trained probes/SAEs/adapters**, no free-form LLM noun paraphrase. Pre-register hypotheses/variants, report exact feature-window construction (fps/frames/stride/overlap/VRAM/throughput/storage), matched candidate budget and latency vs `dense_l14_otsu30`, and a kill gate (if no clear `dev6` gain, do not run a 415-clip V-JEPA pass; report negative).
3. **Official `nlq_val` preparation in parallel, independent of V-JEPA:** document local v2.0 annotation (`date 230105`, `303` videos / `415` clips / `4,554` total / `4,552` non-empty queries) vs LTE's unverified `5,462`; do not adopt LTE's count. Verify `ego4d` CLI credentials/bandwidth, download the remaining `391` clips (`~27.5 GiB`, `164 GiB` free) with manifest/integrity checks, then ingest dense `PE-Core-L-14-336` (`~3.1 h`, `~0.33 GiB` FP16 index) once the GPU is free of short V-JEPA feasibility runs. Keep official-val evaluation locked to one pre-registered config (test server for final claims; no iterating/tuning on the unseen 385 clips).
4. **VQ2D**: bounded `dev15`-only tiled/multi-crop DINOv2 routing + query-expansion branch remains secondary; keep `heldout35` untouched. Do not displace NLQ ranking/V-JEPA work.

---

## 13. Update 2026-12-15 (after Response 7) — V-JEPA 2 & VL Filmstrip Gates Negative on `dev6`; Next Bounded Video-Text Dual-Encoder Bet

Verified from Response 7:
- **V-JEPA 2 query-agnostic temporal windows failed the `dev6` gate:** `900` causal `16`-frame `256x256 @ 4 fps` windows (`stride 12`, `9.91x` rt total, `206.21 ms/window`, `1,275.9 MB` VRAM, `2.20 MiB/hr` pooled FP16 latents). `ctx_tgt_diff` separates GT vs BG on `65/89` queries but being query-agnostic boosts competing off-target actions and degrades ranking (`best 0.3034 Hit / 0.1798 otsu@0.3` vs locked `0.3146 / 0.1910`); boundary Otsu flat at `alpha=0.5`, noisy `+3/89` only at tuned `alpha=1.0`. **No 415-clip V-JEPA 2 pass.**
- **Query-clause/change-point/VLM strip checks negative on `dev6`:** deterministic `before/after` asymmetric causal pooling `0.3258 Hit (+1/89) / 0.1798 otsu@0.3`; cosine change-point clustering ties (`0.3146`); local smoothing hurts (`0.2135`); `Qwen2.5-VL-3B` `5x3` filmstrips (`1.34 s/q`) show `#1` position collapse (`87/89` relative order `0.3034`; `86/89` chronological `0.2697`). Keep as negative results; do not revive naive filmstrip selection.
- **Chronicle integration:** Phase-1a dense pipeline ported cleanly (`133 passed`, ruff clean). Good, but engineering should not run ahead of validated method gains.
- **Official-val status:** `282` missing video UIDs (`385` missing clips; `30` already local) saved to `/home/g1/data/ego4d/nlq_val_missing_video_uids.txt`; `lab22` download blocked awaiting `LAB22_API_KEY`. Critical path—must resolve access or documented alternative; full-val claims remain impossible without the remaining clips (or official test-server access).

**Next bounded `dev6` method bet approved: video-text dual encoder (`alibaba-pai/VideoCLIP-XL-v2`) reranking over dense-L14 top-16/32/64 candidate windows.** Caveats/controls:
- **Zero-shot provenance must be verified before trusting results:** model card license is `cc-by-nc-sa-4.0` (non-commercial; research-use disclosure like PE-Core), weight `1.71 GB`, and v2 says "uses more new data" while the paper documents VILD (`Panda-70M`, `VidLN`, etc.). Confirm training data does not include Ego4D or Ego4D-derived annotations; inspect exact committed revision/hash and preprocessing/implementation. If v2 data provenance is unverifiable, use v1 with documented data or drop.
- **Protocol:** `nlq_dev6` only (never `heldout24`/official val for selection); top-16/32/64 candidates from the locked dense-L14 index, fixed burst construction (8-frame bursts; pre-specify at most 2 burst scales, e.g., local vs wider context, no grid sweep), exact mapping of 400-frame candidate timestamps to bursts, matched candidate budget; report ranker/rerank metrics (`Rank-1 Hit`, `R@1@0.3/@0.5`, `R@5@0.3/@0.5`, oracle selector over candidate set) and compare directly to `dense_l14_otsu30`; separate standalone score vs additive/fusion with PE-Core using pre-registered weighting, not post-hoc sweep.
- **Efficiency reality check:** report text + 8-frame burst encode latency/VRAM, on-demand local decode vs full-clip precompute storage (`MiB/hr`), and 8 GB feasibility. If full-val ingest requires another heavy per-clip pass, gate on dev6 gain first.
- **Gate:** if no clear `dev6` gain over `dense_l14_otsu30` (roughly >= +2-3 pp `R@1@0.3` or meaningful Rank-1/reordering improvement at acceptable latency/VRAM), record negative and stop; do not run full-val dual-encoder ingest. If positive, freeze config before official-val/test-server eval (subject to resolving official clip access).

**Secondary fallback ideas only if dual encoder fails:** avoid more single-frame PE-Core heuristics/LLM paraphrases; consider a position-debiased focused VLM verifier on single frames/pairs at matched latency (optional heavy mode), multi-occurrence/state-order constraints using exact-noun spans, or bounded VQ2D DINOv2 routing branch. Do not let VQ2D displace NLQ.

---

## 14. Update 2026-12-15 (after Response 8) — VideoCLIP-XL-v2 Negative on `dev6`; Approve Bounded Position-Debiased Binary VLM Verifier Probe

Verified from Response 8 (`runs/nlq/nlq_dev6_videoclipxl.json`):
- **VideoCLIP-XL-v2 fails `dev6` gate; dropped, no `heldout24`/official-val pass:** `vcxl_v2_only` `0.2360 Hit (-7.87 pp [-14.63, -2.27]) / 0.5393 Any5 / 0.1236 otsu@0.3 / 0.0674 otsu@0.5`; pre-registered fusion `0.2584 Hit (-5.62 pp [-13.33, +1.05]) / 0.6067 Any5 / 0.2022 otsu@0.3 (+1.12 pp [-6.41, +8.24]) / 0.1236 otsu@0.5`. Reversed-time control is identical on Hit/Any5 (`0.2360 / 0.5393`) — temporal order is not used; on-demand Top-16 burst cost `5.421 s/q` median (`3.410 s` seek/decode + `2.011 s` GPU); full precompute `11.63×` rt, `3,810.3 MB` VRAM, `2.63 MiB/hr`.
- **Fallback approved: position-debiased binary log-probability VLM verifier (`qwen2.5vl:3b`, Ollama exact `top_logprobs`) on `dev6` only.** Score each locked dense-L14 `Top-K` candidate independently (`log P(Yes) - log P(No)`, z-normalized per query) to avoid list-position bias. Pre-register one prompt schema and at most one primary burst config (+ one secondary comparison); never pass candidate index/order/timestamp to the prompt; measure prompt prefill latency and peak VRAM on 8 GB first (PE-Core + 3B VLM may not co-reside—measure sequential load/unload overhead and report it). Evaluate on `dev6` top-8 (or pre-registered K=8/16) vs locked `dense_l14_otsu30`, reporting standalone selector metrics, oracle selector over candidate set, candidate score separation diagnostics, and matched latency/bytes. Gate: no clear `dev6` gain (`~>= +2-3 pp R@1@0.3` or meaningful Rank-1 reordering at acceptable latency/VRAM) -> record negative and stop. `heldout24` remains spent for Phase-1a; if positive, do not retune on it; a single frozen-config diagnostic may be reported as explicitly reused/exploratory, while real validation requires full official `nlq_val`/test server once the `LAB22_API_KEY` blocker is resolved.
- **Official-val blocker remains critical path** (`385/415` clips missing, `LAB22_API_KEY`); no full-val/SOTA claim possible until resolved.

---

## 15. Course Correction (User Feedback, 2026-12-15) — Stop Plug-and-Play Backbone Probing; Build/Optimize One Mechanism

**Diagnosis accepted:** the recent phase has been breadth-first *plug-and-play* evaluation of off-the-shelf models (LLMs, V-JEPA, VideoCLIP-XL, VLM strips/verifier) rather than optimizing a coherent system. Each backbone was designed for a different objective/interface (exocentric web video-text, clip-level temporal windows, generative VLM), and scoring it via a quick cosine/z-score/burst wrapper does not test the architecture the way it was meant to work. On `dev6` (`n=89`) this mostly yields noisy negatives and doesn't produce a method contribution. We currently have a strong dense-retrieval edge baseline + negative-results log, not yet a paper-level method.

**New operating rules:**
1. **Freeze `dense_l14_fp16 + vis_otsu_30_18` as the baseline.** Finish any in-flight binary VLM verifier run only as a final timeboxed plug-in diagnostic; **no further new backbone/model-swap probes** unless a written hypothesis specifies the mechanism, native interface, predicted failure modes, matched baselines, and how it differs from the frozen baseline.
2. **Commit to a mechanism-centric method, not model swapping.** Candidate directions (pick one, write a method spec, then optimize components on a proper dev split):
   - **M1 — Test-time transductive occurrence/state disambiguation** on the dense-L14 index: query-conditioned temporal/visual graph over top-K candidates/frames, contrastive pseudo-labeling/graph diffusion/hard-negative calibration per clip, and multi-occurrence/state-order constraints. Low compute, uses existing cache, directly attacks the top-16 recall vs top-1 gap.
   - **M2 — Egocentric event/state memory:** segment each clip into state/event segments, ground query nouns/actions via object-region tracks (DINOv2/VQ2D branch) and deterministic exact-noun temporal constraints (`before/after/first/last/count`), then decode intervals at segment boundaries. More ambitious/engineering-heavy; must share region/query-expansion code with VQ2D.
   - Do not combine M1/M2 or add backbones until one shows a clear `dev6` gain and a method spec is reviewed.
3. **Evaluation scale prerequisite:** `dev6` (`89` queries) is too small to optimize an architecture; stop treating ±1-3 query changes as evidence. Unblock official `nlq_val` access (`LAB22_API_KEY` or documented alternate official download route) so a properly sized dev/tuning split can be used with disclosure and final test-server/full-val evaluation. Until unblocked, keep manifests/scripts ready and avoid further micro-sweeps on `dev6`/`heldout24`.
4. **Every experiment must be tied to the architecture's intended mechanism** and report matched baseline, latency/bytes/VRAM, per-query rows, and honest CIs; no "plug model X and tune one scalar on 89 queries" cycle.

---

## 16. Follow-Up (User Feedback) — Deep Native-Interface Evaluation of V-JEPA 2 and VideoCLIP-XL-v2 on `dev6`

The initial V-JEPA 2 and VideoCLIP-XL-v2 negative probes used wrappers that did **not** test either architecture on its native interface (V-JEPA was used query-agnostically; VideoCLIP-XL was used on ad-hoc top-16 bursts where reversed-time controls matched). Before discarding them, run one bounded, well-designed `dev6` (`n=89`) evaluation for each, with pre-registered hypotheses/variants (no large grid sweeps), matched baselines (`dense_l14_otsu30`), per-query rows/CIs, latency/VRAM/bytes, and honest gates. `heldout24` is spent; no tuning there or on official val; provenance remains zero Ego4D-trained weights/probes/SAEs, MIT for V-JEPA 2 and `cc-by-nc-sa-4.0` research-use disclosure for VideoCLIP-XL-v2.

### V-JEPA 2 (`facebook/vjepa2-vitl-fpc64-256`, encoder-only) — test query-conditioned spatiotemporal contribution
Why initial test was insufficient: `ctx_tgt_diff`/`err_mean` was query-agnostic and blended globally over all frames; query-agnostic action novelty boosts competing off-target actions. Test the actual ranking/occurrence bottleneck on the same dense-L14 Top-K candidate sets:
- **V1 — query-conditioned per-clip cross-modal projection (primary, label-free/test-time):** align PE-Core text/frame space to V-JEPA window feature space on each clip's own frames/windows (e.g., ridge/CCA/Procrustes fit without any GT or Ego4D training), project the query into V-JEPA space, score windows/candidates, and evaluate reranking on locked dense-L14 Top-K (`K=8/16/32`) plus full-clip retrieval. Report separately as test-time transductive (no labels, no Ego4D training) and compare to dense-L14 + a shuffled/random projection control to prove any gain is real temporal signal.
- **V2 — candidate-conditional temporal state context:** use V-JEPA features around each Top-K candidate (before/after state difference/persistence, native temporal window) to re-rank candidates; report oracle selector over Top-K, GT vs non-GT score separation, How often Top-1 switches in the right/wrong direction, and template breakdown (`before/after`, `put/take`, `count`, other). Test native window sampling (`fpc64-256`: 64 frames) vs the earlier 16-frame diagnostic if 8 GB allows; report VRAM/throughput.
- **Controls:** same frame-to-timestamp mapping as dense-L14 (`400` uniform frames), matched query latency/bytes; give both full-clip precompute (`MiB/hr`, `×` real-time, VRAM) and on-demand local window cost; use at most a small pre-registered set of projection/aggregation choices (not a grid). **Gate:** if no clear `dev6` gain (`~>= +2-3 pp R@1@0.3` or meaningful Rank-1 reordering over `dense_l14_otsu30` at acceptable cost), record rich negative diagnostics and drop; if positive, freeze one config before any official-val/test-server eval.

### VideoCLIP-XL-v2 (`alibaba-pai/VideoCLIP-XL-v2`, revision `552b6980`) — test as a native clip/text retriever
Why initial test was insufficient: scoring only 8-frame 4s bursts on static top-16 frames with short question strings does not match its VILD long-description/video-clip pretraining; reversed-time invariance needs deeper diagnosis.
- **C1 — native full-clip window retrieval:** encode 8-frame (or otherwise native-sampled) windows over the full clip at at most 2 pre-registered temporal scales (e.g., short action window vs longer state window with uniform frame sampling), score all windows against the query, map to frames/intervals, and report standalone `Rank-1`/`Any-Hit@5/16/32`/`R@1@0.3/@0.5` and one pre-registered fusion with dense-L14 on `dev6`; this checks whether it can propose/retrieve occurrences rather than only rerank static candidates.
- **C2 — text-interface alignment (≤2 pre-registered query prompts):** original query plus at most one deterministic template/description formulation retaining the exact query nouns/verbs (no free-form LLM paraphrase), since the model was trained on long descriptions; do not run a prompt grid. Verify tokenizer/max-length handling.
- **C3 — temporal-order diagnosis:** compare forward vs reversed vs shuffled-frame bursts and wider motion spans; the identical reversed-time result earlier suggests either order-insensitivity or near-duplicate burst frames. Report whether forward time beats reversed above CI noise on matched candidates; if not, document the limitation clearly rather than treating one scalar blend as the final verdict.
- **Cost/controls:** report full precompute (`11.63×` rt, `3,810 MB` VRAM, `2.63 MiB/hr`) and on-demand burst decode (`5.42 s/q` currently too slow for edge) plus any cheaper caching option; matched candidate budget and latency. **Gate:** same clear `dev6` gain bar before any full-val precompute/fusion; otherwise record negative diagnostics and drop.

### Prioritization
Run these two deep `dev6` evaluations before committing to M1/M2 only if the coder agrees they are quick/timeboxed; do **not** let them become open-ended model tuning. They are the last architecture-specific tests before mechanism work (M1/M2). Official `nlq_val` access (`LAB22_API_KEY` / alternate route) remains the critical path for any official-scale claim.
