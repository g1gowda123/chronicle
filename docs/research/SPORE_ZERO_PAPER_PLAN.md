# SPORE-Zero Research Paper Blueprint

**Status:** Revised 2026-12-15 after the frozen single-shot `nlq_heldout24` (`24` clips / `359` queries, subset) result. Results slots are placeholders; no unmeasured numbers are claimed. The initial LLM Event-State Program (ESP) / local-`4 fps` / 8-channel-DP stack was falsified on `dev6` and is **not** part of the paper's method; `adaptive_med_050` was also rejected on `heldout24` in favor of simpler `vis_otsu_30_18`. The locked Phase-1a primary is **dense `PE-Core-L-14-336` (`400` uniform frames, FP16) + zero-decode `vis_otsu_30_18` boundary decoding**; full official-val evaluation and a ranking/state-order method component (V-JEPA 2 feasibility) are pending. See `SPORE_ZERO_STRATEGY.md` §8–§12 for the audit trail.
**Companion strategy:** [SPORE_ZERO_STRATEGY.md](SPORE_ZERO_STRATEGY.md)  
**Baseline empirical draft:** [SPORE_PAPER_SUBMISSION.md](SPORE_PAPER_SUBMISSION.md) (`v3` systems/negative-results baseline; retain as diagnostic foundation, do not treat as the final method paper).

---

## 1. Working Title Options (provisional)

1. **SPORE-Zero: Dense Multimodal Memory for Zero-Shot Egocentric Moment Retrieval on Consumer GPUs** (recommended provisional; rename only if a stronger method component is validated)
2. Compact Zero-Shot Egocentric Video Memory on 8 GB: Dense Frame-Text Indexing and Training-Free Boundary Decoding
3. From Sparse Reranking to Dense Retrieval: Zero-Shot Egocentric Moment Retrieval at the Edge

Do not use "Event-State Program Grounding" in the title unless that component is redesigned and validated; the LLM ESP parser failed on `dev6`.

## 2. One-Sentence Thesis (current evidence)

> On consumer GPUs, zero-shot egocentric moment retrieval is substantially improved by replacing sparse candidate reranking and fixed `±4 s` intervals with a compact dense frame-text memory (`PE-Core-L-14-336`, `400` frames/clip, `2 KiB/frame` FP16) and zero-decode training-free multi-scale boundary decoding, with no Ego4D-trained weights and no archive/MP4 seeks at retrieval time.

## 3. Proposed Abstract Skeleton

> Long-horizon egocentric video memory on consumer hardware (`8 GB` VRAM) must localize moments from natural-language queries without Ego4D-trained weights or heavy per-frame VLMs. Ceiling diagnostics on Ego4D-NLQ `dev6` show that `400` uniformly sampled frames already cover `98.9%` of ground-truth moments (`100%` within `±1.5 s`), so the primary bottleneck is candidate ranking/state order, with interval boundary decoding second. We introduce **SPORE-Zero**, which (i) builds a compact dense index with `PE-Core-L-14-336` (`5.86 MiB/hr` raw FP16 = `2 KiB/frame`, `18.09×` real-time total decode+encode, `3,465 MB` peak VRAM) that removes the need for a stored JPEG/WebP archive or MP4 seeks at query time (`<10 ms/query` retrieval); (ii) replaces sparse Stage-2 reranking with the single dense encoder (which beats all tested sparse fusion variants on `dev6` at identical index bytes and lower query cost); and (iii) decodes intervals with a zero-decode, training-free Otsu window rule (`vis_otsu_30_18`); a more aggressive `dev6`-selected `adaptive_med_050` rule is tested and rejected after it fails to transfer on the frozen `heldout24` subset, and local `4 fps` re-decoding is falsified (`+1.891 s/q`). On Ego4D-NLQ (`[official split]`), SPORE-Zero achieves `[TBD]` `R@1@0.3` and `[TBD]` `R@1@0.5` at `[TBD] s/query` on an `8 GB` RTX 4060 Laptop GPU. Ablations and ceiling diagnostics quantify `[component contributions]` and document negative findings (LLM query paraphrase, hand/affine gating, contact-sheet VLM readers, local `4 fps` boundary refinement, naive embedding-delta motion, `adaptive_med_050` transfer failure). Optional label-free video-native temporal evidence (`V-JEPA 2/2.1`, no Ego4D-trained probes/SAEs) is evaluated only after the primary lock; `[include only if it yields a vetted dev6 gain]`.

No target numbers should be filled in until measured on official splits. Do **not** describe `heldout24` (`24` clips / `359` queries) results as SOTA or as full-val parity.

## 4. Contributions (to be verified by experiments; scope claims to evidence)

1. **Dense compact zero-shot memory + query-time/ingest Pareto.** A single `PE-Core-L-14-336` dense `400`-frame FP16 index (`2 KiB/frame`, `5.86–5.95 MiB/hr` depending on clip-hour normalization) that removes sparse reranking and the stored-frame archive/seek path, with measured ingest throughput, VRAM, latency, and gains:
   - `dev6` (`n=89`, design): `Rank-1 Hit 0.1910 -> 0.3146`, `Any-Hit@5 0.5169 -> 0.5955`, `R@1@0.3 0.1124 -> 0.1910 otsu30 -> 0.2135 adapt50`, `R@1@0.5 0.1124 -> 0.1236`.
   - `nlq_heldout24` (`24` clips / `359` queries, single-shot subset, **not SOTA**): `Rank-1 Hit 0.2284`, `Any-Hit@5 0.4763`, `Any-Hit@16 0.6713`, `Any-Hit@32 0.7382`, `R@1@0.3 0.1337`, `R@1@0.5 0.0808`, `R@5@0.3 0.2674`, `R@5@0.5 0.1504`; vs prior Stage-2 primary `k5_pe_l14_plus_b16`: `Any-Hit@5 +6.69 pp [+1.36, +12.26]`, `R@1@0.5 +2.51 pp [+0.28, +5.06]`, `R@1@0.3 +1.95 pp [-1.18, +5.46]` (ns), `Rank-1 Hit tied`; `17.93×` rt ingest, `3,465.2 MB` VRAM, `8.80 ms/q` warm retrieval, no archive/MP4 seek. `adaptive_med_050` was rejected on heldout; locked boundary rule is simpler `vis_otsu_30_18`.
   - *Honesty note:* `2 KiB/frame` is the same raw embedding size as `B-16`, but the encoder is heavier (`3,465 MB` peak VRAM, `17.93×` total real-time vs `29.55×` for `B-16`); do not imply equal compute cost. Full official-val generalization must be reported honestly; `heldout24` is a 24-clip subset only.
2. **Zero-decode training-free boundary decoding, with falsified alternatives.** Locked primary uses simple zero-decode `vis_otsu_30_18` (`dev6` `R@1@0.3 0.1910 / R@1@0.5 0.1124`; `heldout24` subset `0.1337 / 0.0808`). `adaptive_med_050` won on `dev6` (`0.2135 / 0.1236`) but **failed to transfer** on `heldout24` (`0.1309 / 0.0780` vs `0.1337 / 0.0808`, CIs crossing zero) and was rejected per pre-registered simplification; local `4 fps` re-decoding was falsified earlier (`0.1461 / 0.1011`, `+1.891 s/q`). Add deterministic span-grounded temporal constraints or V-JEPA temporal evidence only if they show a vetted `dev6` gain over the locked primary.
3. **Official-scale zero-shot evaluation and diagnostics** on Ego4D-NLQ (and Ego4D-VQ2D secondary where applicable) with full paired clip-bootstrap CIs, latency/storage/VRAM accounting, template/query-type breakdowns, and clearly separated zero-shot vs supervised references. **No SOTA claim** unless full official val/test-server results justify it under a verified comparable protocol.
4. **Ceiling diagnostics and falsified design axes.** Rank-vs-boundary headroom on `dev6` (scoped as `dev6`-only; heldout ceiling measured separately) and on the `heldout24` subset (`400f` exact GT coverage `0.961`, `Any-Hit@16 0.6713`, `Rank-1 Hit 0.2284`), plus negative findings: LLM decomposition with placeholder nouns (`qwen2.5:1.5b` `0/89` Rank-1 Hit change, `7b` `+1/89` at `+1.18 s/q`/`4.7 GB`), hand/affine gating, `ObjectCapsule` proposals, free-form `Qwen2.5-VL-3B` contact sheets and `5x3` filmstrips (`#1` position collapse), local `4 fps` refinement, `adaptive_med_050` transfer failure, query-agnostic V-JEPA 2 temporal windows (`0.3034` vs `0.3146` Hit on `dev6`), `VideoCLIP-XL-v2` dual encoder (`0.2360` Hit, reversed-time control identical on Hit/Any5, `5.42 s/q` on-demand), naive embedding-delta motion.

**Optional Phase-2 contribution (only if validated on `dev6`):** label-free video-native temporal evidence (e.g., `V-JEPA 2/2.1` encoder features, MIT-licensed checkpoint, used for temporal segmentation/state-change/boundary evidence—not text alignment; no Ego4D-trained probes/SAEs). Keep out of contributions until measured.

## 5. Related Work Positioning (for the paper)

| Line of work | Representative | What SPORE-Zero adds / differs |
|---|---|---|
| **Zero-shot / training-free temporal grounding** | P2S (`arXiv:2512.10363`), GranAlign (`arXiv:2601.00584`), Agentic Window Search (`arXiv:2610.23910`), DART (`arXiv:2607.00672`) | Dense compact egocentric memory + zero-decode boundary decoding + efficiency Pareto; not merely query rewriting or candidate-frame reranking. Deterministic temporal constraints only if validated. |
| **Egocentric NLQ retrieval & edge memory** | AKS (CVPR 2025), ReKV (ICLR 2025), EgoRAG (CVPR 2025), **LTE** (`arXiv:2609.04802v3`, numbers as reported in its Table 1/2: NLQ val `5,462` queries stated, `28.75% R@1@0.3 / 55.10% R@5`; VQ2D `0.36 stAP / 59.5% Succ`) | Much cheaper single-GPU/`8 GB` memory footprint; no 3D reconstruction/octree/object-caption memory. **Citation caveat:** LTE numbers were read from its v3 HTML on 2026-12-15, but its stated `5,462` NLQ-val queries conflict with local Ego4D v2 `nlq_val` (`4,554` total / `4,552` non-empty over `303` videos/`415` clips); its “zero-shot” label and training-data/protocol details are unverified, and it runs on an `80 GB` A800 with SAM3/ViPE/Qwen3-VL-8B/Qwen3-8B. Do not treat LTE as a direct like-for-like reference bar or cite its VQ2D numbers as a SOTA target until split/protocol/definition are reconciled. |
| **Training-free VQ2D / visual grounding** | RELOCATE (CVPR 2025; `0.41 tAP@0.25` as reported in LTE table—verify primary source), REN (NeurIPS 2025), SAM 3 (`arXiv:2511.16719`), RETAIN (`arXiv:2612.00920`), EgoHieraLoc (`arXiv:2608.09656`) | Shared response-track/query-expansion machinery between VQ2D and NLQ if pursued; bounded local tracking for 8 GB; careful zero-shot vs generically trained distinction. |
| **Video foundation / representation learning** | PE-Core (`arXiv:2504.13181`), DINOv2, SigLIP2, V-JEPA 2 (`arXiv:2506.09985`) / 2.1 (`arXiv:2603.14482`), probes (`arXiv:2609.01551`), SAE (`arXiv:2611.41299`) | Web-pretrained `PE-Core-L-14-336` dense index as primary; V-JEPA 2/2.1 only as optional **label-free temporal structure**, not Ego4D-trained probes/SAEs. |
| **Egocentric interaction priors** | Hand Trajectory Fusion (CVPRW 2026, `arXiv:2606.02962`) | Not in main method (`MediaPipe` dropped globally); cite only as related work/falsified additive-gating direction. |

**Citation discipline:** Every baseline number in the eventual paper must be checked in the primary paper (not only a secondary table). Reconcile OSGNet's reported `32.56` (in LTE Table 1) vs the previously seen `~31.63` from its own source before citing either; likewise verify VQ2D RELOCATE/REN numbers from primary papers.

## 6. Paper Outline

1. **Introduction** — cost/accuracy tension of long egocentric memory on 8 GB; ranking/boundary bottleneck evidence on `dev6` (explicitly `dev6`-scoped); contributions.
2. **Related Work** — table above; clarify zero-shot vs supervised vs generic-data training; protocol caveats for concurrent systems.
3. **Problem Formulation & SPORE-Zero Method**
   - 3.1 Problem: query → temporal segment(s) under IoU metrics; zero-shot constraints; hardware budget.
   - 3.2 Dense compact ingest & storage: `PE-Core-L-14-336`, `400` uniform frames, FP16 `1024-D` (`2 KiB/frame`, `5.86 MiB/hr` on `dev6`; per-frame bytes stated alongside clip-hour normalized value), `18.09×` total real-time, `3,465 MB` peak VRAM, retrieval via CPU dot products (`<10 ms/q` end-to-end text encode + search) with no archive/MP4 seek for retrieval. Explain why the archive/Mode B path is retired for the primary method and retained only for the `v3` baseline.
   - 3.3 Single-encoder retrieval: dense L14 vs sparse `B-16` reranking/fusion; `dev6` evidence and negative fusion grid; zero-shot weight provenance.
   - 3.4 Zero-decode boundary decoding: locked `vis_otsu_30_18`, width/edge-buffer behavior, `adaptive_med_050` `dev6`-to-`heldout24` transfer failure, local `4 fps` falsification; deterministic span-grounded temporal constraints only if included.
   - 3.5 Optional label-free video-native temporal evidence (`V-JEPA 2/2.1` encoder, no Ego4D probe/SAE) — only if a vetted `dev6` gain over the locked primary exists; otherwise report as ablation/negative.
   - 3.6 Optional test-time per-clip self-supervision — only if validated; keep separate from Ego4D training.
   - 3.7 Complexity, memory, storage, and privacy/retention analysis (compact embedding index; no stored JPEG archive in primary).
4. **Experiments**
   - 4.1 Datasets/Splits: Ego4D-NLQ official val/test-server; Ego4D-VQ2D; `dev6` design-only disclosure; `heldout24` single-shot subset; full dataset counts; annotation version caveat (`nlq_val` v2.0 `4,554`/`4,552`).
   - 4.2 Metrics & implementation details; paired clip-cluster bootstrap; zero-shot weight provenance/licensing; hardware (`RTX 4060 Laptop 8 GB`) and timing protocol.
   - 4.3 Main results: NLQ table on full official split (if reached) with zero-shot/training-free comparisons separated from supervised; `heldout24` clearly labeled as 24-clip subset (and never called SOTA); VQ2D table only if official-scale results exist.
   - 4.4 Accuracy–latency–storage Pareto (ingest `×` real-time, query `ms/q`, `MiB/hr` + `bytes/frame`, VRAM), including `v3` baseline comparisons.
   - 4.5 Ablations: `B-16` vs dense `L-14-336`; sparse fusion; boundary rules (`±4 s`, `vis_otsu_30_18`, blind `lw=90`, `adaptive_med_050`, local `4 fps`); optional V-JEPA/temporal constraints; deterministic constraint ablation if added.
   - 4.6 Ceiling analysis & failure taxonomy: `dev6` coverage/ranking/boundary headroom; heldout/official ceiling diagnostics; template/query-type breakdown; negative findings (LLM paraphrase, gating/capsules/VLM contact sheet/local 4fps/naive deltas).
5. **Limitations, Ethics, Privacy & Deployment** — compact index retention/privacy note (no stored JPEG archive in primary), zero-shot pretraining overlap caveat, `PE-Core` licensing/commercial-use caveat, evaluation scope, failure cases.
6. **Conclusion** — method takeaway + reproducible release.

## 7. Figures and Tables Plan

| ID | Type | Content | Data source |
|---|---|---|---|
| Fig. 1 | Diagram | SPORE-Zero architecture: dense `PE-Core-L-14-336` ingest/index → CPU text-frame retrieval → zero-decode boundary decoding → optional Phase-2 label-free temporal evidence | Method design |
| Fig. 2 | Plot | Ceiling diagnostics: `Any-Hit@k` (k up to 400), anchor coverage, boundary oracle IoU, failure-type bars; `dev6` and heldout/official separately | Phase 0 JSON + heldout |
| Fig. 3 | Pareto plot | `R@1@0.3` vs query latency (`ms/q`) and ingest/storage (`×` rt, `MiB/hr`, VRAM) vs `v3` baseline/variants | Official eval / dev6+heldout |
| Fig. 4 | Qualitative | Before/after/put/take/count examples with frame strips and score curves | Dev6 illustration only (label clearly; no cherry-picked heldout claim without counts) |
| Table 1 | Main NLQ | Official NLQ val/test: `R@1@0.3`, `R@1@0.5`, `R@5@0.3`, `R@5@0.5`, latency, backbone weights/zero-shot status, paired CIs; explicit protocol notes | Official eval |
| Table 2 | VQ2D | `tAP@0.25`, `stAP@0.25`, Recovery, Success, efficiency, latency (only if official-scale results) | `vq_val`/official |
| Table 3 | Ablations | Component deltas on dev6 → locked heldout / official subset | Eval scripts |
| Table 4 | Per-template | before/after, put/take, count, first/last, other with n and metrics | Per-query rows |
| Appendix | Systems/Hygiene | Provenance, script/config hashes, split manifests, negative results, privacy details, license notes | Manifests |

## 8. Claim Checklist Before Submission

- [ ] Official split numbers with `n` clips/queries and exact metric definitions (point-hit vs `@0.3/@0.5` never conflated); `heldout24` labeled as 24-clip subset.
- [ ] **No SOTA wording** unless full official val/test-server results justify it under a verified comparable protocol; never imply parity from a subset.
- [ ] LTE/RELOCATE/OSGNet/REN numbers verified from primary papers and reconciled with local annotation versions; protocol/zero-shot definition/query counts disclosed; supervised numbers clearly separated.
- [ ] Zero-shot provenance table: every encoder/LLM/adapter's pretraining data and licensing; explicitly state no Ego4D-trained weights/probes/SAEs in SPORE-Zero; note `PE-Core` license caveat.
- [ ] All ablations matched for candidate/frame budget, frame source (`MP4`/JPEG/WebP where legacy), and end-to-end latency; FP16/FP32 labels consistent; report `bytes/frame` alongside `MiB/hr` and distinguish embedding bytes from encoder VRAM/throughput.
- [ ] Paired clip-cluster bootstrap CIs + discordant counts persisted as per-query rows/artifacts; no cross-script metric mixing.
- [ ] `dev6` selection disclosed; frozen config hash/manifest before `heldout24`; no tuning on `heldout24`/`heldout35`; one-shot heldout record kept.
- [ ] Ceiling claims scoped: “ranking is primary bottleneck on `dev6`”; heldout/official ceiling reported only after measurement.
- [ ] Failure analysis + ceiling numbers included; negative results integrated as scientific findings, not hidden (LLM ESP, MediaPipe, ObjectCapsule, VLM contact sheet, local 4 fps, sparse fusion, naive deltas).
- [ ] Reproducibility package: scripts, manifests, config hashes, evaluation commands, artifact links.

## 9. Relationship to Current Draft and Venue Plan

- **Current `SPORE_PAPER_SUBMISSION.md`:** freeze as the `v3` empirical systems baseline/negative-results report; do not claim SOTA from `heldout24`. Its tables/negative findings become baseline rows, motivation, and ablation context in the new paper.
- **New paper:** write in Markdown first once `heldout24` and (ideally) official-val results are vetted; produce LaTeX for submission later. Target venues: CVPR/ICCV/ECCV/NeurIPS/WACV main or Ego4D/egocentric-video workshops depending on final results and deadline. No venue/target dates assumed until official results are in.
- **Release narrative:** reproducible zero-shot edge memory toolkit + diagnostic benchmark scripts + honest negative findings. If full official results do not beat the strongest reported systems, frame honestly around the compact zero-shot edge Pareto frontier, dense-memory retrieval simplification, and quantified bottleneck/failure analysis rather than an unsupported SOTA claim.
