# Ego4D Public Benchmark Evaluation (NLQ & VQ2D)

- **Branch / Remote:** `research/spore-perception` (`chronicle` / `spore-perception` mirror)
- **Frozen Evaluation Tag & Commit:** `spore-eval-v3` (`f1eaad229b3e6ce55318f21e8e8dda9ae2d2c36b`, superseding `spore-eval-v1` `5c70452` & `spore-eval-v2` `e54c6c1`)
- **Date:** 2026-12-15
- **Hardware:** NVIDIA RTX 4060 Laptop GPU (8 GB VRAM), local Ego4D v2.1 clips via `lab22` (`>=175 GB` free on `/home`), CUDA `ollama` (`qwen2.5vl:3b`).
- **Committed Manifests & Raw Metrics Summary:** [`docs/research/manifests/`](manifests/) (`vq_dev15_uids.txt`, `vq_heldout35_uids.txt`, `nlq_dev6_uids.txt`, `nlq_heldout24_uids.txt`, [`benchmark_summary.json`](manifests/benchmark_summary.json)).

---

## 1. Splits, Pre-Registration, and Provenance

All four Ego4D v2.1 validation splits have **zero `video_uid` overlap**:

| Split | Clips / Videos | Valid Queries | Purpose & Provenance |
|---|---:|---:|---|
| `vq_dev15` | 15 / 15 | 93 | Bug discovery (`clip_fps`, FIFO eviction), DINOv2 selection, `score_z` calibration, and DINOv2-224 routing (`v3`). |
| `vq_heldout35` | 35 / 35 | 209 (`210` raw; 1 `is_valid=False`) | Initially run frozen pre-P0+P1 (`0.0789`), then `dev15`-motivated P0+P1 (`0.0927`), `task-594` gating ablation (`0.0980` vs `0.0999`), and `v3` DINOv2-224 routing (`0.0971`). **Labeled honestly as cross-split validation after dev-derived fixes.** |
| `nlq_dev6` | 6 / 6 | 89 (0.80 h) | Pre-test pipeline check (`_raw_uniform_timestamps`, power/MDE) and design/tuning of `v3` causal z-normalized dual-channel fusion (`Any-Hit@5: 0.2584 -> 0.4494`). |
| **`nlq_heldout24`** | **24 / 24** | **359** (3.15 h) | **Untouched held-out NLQ split:** `v1` baseline evaluated single-shot (`0.1922` / `0.0919`), then `nlq_dev6`-designed `v3` z-fusion evaluated once without tuning on held-out (`0.2702` / `0.0864`, `tIoU>=0.3 0.0446`). |

---

## 2. Ego4D-NLQ: SPORE as a Sparse Front-End for VLMs (Primary Positive Result)

Prompted with open-ended natural-language queries across untrimmed 8-minute clips (`474 s` mean), **SPORE-5** (`k=5` retrieved context frames, `0` detector calls at query time) is compared directly against **Raw-Uniform-5** (sampled midpoint-uniformly from the raw `.mp4` at identical `640 px` max width, JPEG `q=82`, $2\times 3$ contact sheet $256\times 192$/tile, temperature `0.0`, and `Qwen2.5-VL-3B` prompt via [`scripts/eval_nlq.py`](../../scripts/eval_nlq.py)).

![Ego4D-NLQ Retrieval Pareto & VLM Results](figures/nlq_pareto.png)

### 2.1 `nlq_heldout24` Equal-Budget VLM Results (`24` unseen videos, `n=359`, `k=5`)

95% confidence intervals use paired **clip-cluster bootstrap** (`B = 10,000` resamples over 24 clips):

| Metric | SPORE-5 (`v3`, `95% CI`) | Raw-Uniform-5 (`95% CI`) | Paired Delta (`95% CI`) | Discordant (`SPORE>Unif / Unif>SPORE`) |
|---|---:|---:|---:|---:|
| **VLM Point-Hit** (`±1.5 s` tol, primary) | **0.0864** `[0.0597, 0.1130]` | 0.0279 `[0.0111, 0.0457]` | **`+0.0585`** **`[+0.0314, +0.0858]`** | `28 / 7` (`3.1×`) |
| **VLM `R@1, tIoU >= 0.3`** | **0.0446** `[0.0282, 0.0616]` | 0.0056 `[0.0000, 0.0172]` | **`+0.0390`** **`[+0.0198, +0.0580]`** | `16 / 2` (`8.0×`) |
| **VLM `R@1, tIoU >= 0.5`** | **0.0195** `[0.0057, 0.0355]` | 0.0000 `[0.0000, 0.0000]` | **`+0.0195`** **`[+0.0057, +0.0355]`** | `7 / 0` |
| **Retrieval `Any-Hit@5`** | **0.2702** `[0.2117, 0.3261]` | 0.1226 `[0.0881, 0.1543]` | **`+0.1476`** **`[+0.0838, +0.2131]`** | `77 / 24` (`2.2×`) |
| **Retrieval `Rank-1 Hit`** | **0.0975** `[0.0669, 0.1282]` | 0.0306 `[0.0144, 0.0483]` | **`+0.0669`** **`[+0.0377, +0.0951]`** | `33 / 9` (`3.2×`) |
| **Retrieval `R@5, tIoU >= 0.3`** | **0.1170** `[0.0805, 0.1563]` | 0.0223 `[0.0083, 0.0386]` | **`+0.0947`** **`[+0.0557, +0.1369]`** | `41 / 7` (`5.2×`) |

- **`v3` vs. `v1` baseline on `nlq_heldout24`:** Causal intra-clip z-normalized dual-channel fusion (`nlq_dev6`-designed, gated on `span > 90 s` and `>= 12` scenes) lifted `Retrieval Any-Hit@5` from `0.1922` (`v1`) to **`0.2702` (`v3`)** (**`+7.80 pp`, `95% CI [+3.19, +11.96]`**, `disc 47/19`) and `VLM R@1 (tIoU>=0.3)` from `0.0390` to **`0.0446`** (with `v1` VLM Point-Hit `0.0919` -> `0.0864`, null `delta -0.0056 [-0.0316, +0.0201]`), while vectorizing query scoring **`2.3×`** (`0.1647 s` -> **`0.0706 s/query`**).
- `nlq_dev6` (`n=89`): `Retrieval Any-Hit@5` `0.2584 -> 0.4494` (`Rank-1`: `0.0899 -> 0.1798`), `VLM Point-Hit` `0.1348 -> 0.1685` (vs `0.0674` uniform), `VLM R@1 tIoU>=0.3` `0.0787 -> 0.0899` (vs `0.0337`), `0.0767 s/query`.
- Query-time NLQ latency (`nlq_heldout24` `v3`): SPORE retrieval **`0.0706 s/query`** (`206.1 KB/query`), VLM pass `1.473 s/query` (`Uniform` cached identical 5-frame clip sheets via Ollama prefix KV cache at `0.232 s/query`; `218.9 KB/query`).

### 2.2 `nlq_heldout24` Retrieval Pareto Sweep (`k = 1..16`, `n = 359`)

| $k$ | SPORE `v3` `Any-Hit` (`v1`) | SPORE `v3` `R@k tIoU>=0.3` | SPORE `v3` KB | Raw-Uniform `Any-Hit` | Raw-Uniform `R@k tIoU>=0.3` | Raw-Uniform KB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | **0.0975** (`0.0780`) | **0.0334** | **41.5 KB** | 0.0139 | 0.0000 | 47.4 KB |
| 2 | **0.1643** (`0.1086`) | **0.0669** | **82.4 KB** | 0.0334 | 0.0056 | 83.6 KB |
| 4 | **0.2423** (`0.1671`) | **0.1086** | **164.9 KB** | 0.1003 | 0.0251 | 165.0 KB |
| 5 | **0.2702** (`0.1922`) | **0.1170** | **206.1 KB** | 0.1226 | 0.0223 | 218.9 KB |
| 8 | **0.3538** (`0.2646`) | **0.1588** | **332.4 KB** | 0.1950 | 0.0613 | 348.1 KB |
| 12 | **0.4262** (`0.3565`) | **0.1950** | **499.8 KB** | 0.2618 | 0.0808 | 515.3 KB |
| 16 | **0.4819** (`0.4429`) | **0.2284** | **667.9 KB** | 0.3370 | 0.0864 | 704.0 KB |

At `k=5` (`206.1 KB`), SPORE `v3` (`0.2702`) already beats `Raw-Uniform k=12` (`0.2618`, `515.3 KB`, **60% fewer evidence bytes**); at `k=8` (`332.4 KB`), SPORE `v3` (`0.3538`) beats `Raw-Uniform k=16` (`0.3370`, `704.0 KB`, **53% fewer evidence bytes** and `1.8×` `R@k tIoU>=0.3`).

---

## 3. Ego4D-VQ2D: Sparse Visual-Crop Localization & Keyframe-Gating Falsification

Visual Query 2D (`query_visual`) asks for the most recent occurrence of a queried object crop. Scored with the official `EGO4D/episodic-memory` VQ2D metrics (`evaluate_vq.py`):

![Ego4D-VQ2D Trade-off & Gating Ablation](figures/vq2d_pareto.png)

### 3.1 `heldout35` Validation Results (`n = 209` valid queries across `35` clips)

| Variant | `tAP@0.25` | `stAP@0.25` | `Recovery@0.50` | `Success` (`stIoU>=0.05`) | Search Eff. | Latency | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Pre-P0+P1 (`heldout35`, Stage 3 v1) | 0.0789 | 0.0358 | 12.06% | 25.84% | 89.32% | 0.643s | Initial frozen run |
| P0+P1 (`heldout35`, `v1`, OpenCLIP route) | 0.0927 | 0.0450 | 16.25% | 24.88% | 85.79% | 3.602s | `Stage12=0.520s + Track=3.082s` |
| **`v3` (`heldout35`, DINOv2-224 route, 0 OpenCLIP)** | **0.0971** | **0.0494** | **16.52%** | **26.32%** | 85.90% | 4.795s | `Stage12=0.781s + Track=4.013s` (`+0.0044 [-0.0319, +0.0405]` vs `v1`) |
| Store-Only OVQ2D (`heldout35`, 0 MP4 reads) | 0.0554 | — | — | — | **92.60%** | **0.593s** | Zero raw-video seeks at query |
| `dev15` OpenCLIP baseline (`n=93`, `--visual-matcher clip`) | 0.0018 | 0.0000 | 0.12% | 5.38% | 92.73% | 4.130s | OpenCLIP stage-2 baseline |
| `dev15` `v3` DINOv2-224 route (`n=93`, 0 OpenCLIP) | 0.2580 | 0.1286 | 9.74% | 27.96% | 84.03% | 5.016s | Selection split (`+37%` tAP vs `v1 0.1881`) |
| *SiamRCNN\* (published, supervised on `vq_train`)* | *0.22* | *0.15* | *32.92%* | *43.24%* | *0% (5 fps)* | *dense* | *Different setting, not directly comparable* |
| *VQLoC\* (published, supervised on `vq_train`)* | *0.31* | *0.22* | *47.05%* | *55.89%* | *0% (5 fps)* | *dense* | *Different setting, not directly comparable* |

- **Cluster-paired bootstrap (`B=500`, 35 clips, P0+P1 vs Pre-P0+P1):**
  - `tAP@0.25`: `+0.0138` (`95% CI [-0.0165, +0.0446]`)
  - `stAP@0.25`: `+0.0091` (`95% CI [-0.0098, +0.0323]`)
  - `Recovery@0.50`: **`+4.19%` (`95% CI [+1.93%, +6.40%]`)** (significant gain from densest-gap eviction + contiguous track interpolation)
  - `Success@0.05`: `-0.96%` (`95% CI [-2.88%, +0.95%]`)

### 3.2 Equal-Budget Gating Ablation on `heldout35` (`task-594`, `n=209`, Official VQ2D Metrics)

Does SPORE's CPU-heavy MediaPipe hand + affine motion gating actually beat equal-budget uniform keyframes for VQ2D when both use DINOv2 routing + Stage-3 tracking over identical JPEG quality-82 images?

| Policy (`k=16` DINOv2 + Stage-3 Track) | `route_r16` | `tAP@0.25` | `stAP@0.25` | `Recovery@0.50` | `Success` | Latency |
|---|---:|---:|---:|---:|---:|---:|
| `spore_dino16` (SPORE Gated) | 0.589 | 0.0980 `[0.0596, 0.1555]` | 0.0575 `[0.0296, 0.1005]` | 14.07% `[9.69%, 18.75%]` | 25.36% `[19.14%, 31.10%]` | 3.227s |
| `uniform_eq_dino16` (Equal-Budget Uniform) | 0.593 | 0.0999 `[0.0612, 0.1570]` | 0.0621 `[0.0334, 0.1042]` | 14.10% `[9.23%, 19.39%]` | 26.32% `[19.62%, 32.54%]` | 3.276s |
| **Paired Delta (`SPORE - Uniform`)** | **-0.004** | **`-0.0019`** `[-0.0429, +0.0332]` | **`-0.0047`** `[-0.0348, +0.0242]` | `-0.03%` `[-4.14%, +3.85%]` | `-0.96%` `[-5.74%, +2.87%]` | — |

**Conclusion from this falsification test:** On VQ2D (arbitrary resting/background objects matched visually by DINOv2), hand+affine gating ties uniform temporal coverage within tight statistical noise. The VQ2D lifting came from DINOv2 dense patch matching, densest-gap eviction, `score_z` calibration, and Stage-3 local tracking — *not* from hand/affine gating. By contrast, on **Ego4D-NLQ** (semantic episodic memory), SPORE's semantic capsule + CLIP index strongly outperforms raw uniform frames at matched $k$.

### 3.3 Causality Audit (`audit_causality.py`, `n = 18` queries on 8-min clips)

Online prefix ingest (`[0, query_ts]`, fresh causal snapshot per query) matched/exceeded offline capped ingest (`[0, T]`): `Offline thit=0.1111, s@0.25=0.0556, mIoU=0.0512` vs `Causal thit=0.1111, s@0.25=0.1111, mIoU=0.0776` (no future-frame inflation).

### 3.4 Combined 50-Clip Appendix Row (Descriptive Only — Dev Set Included)

Across all 50 VQ2D clips (`18,119.3 s` = `5.03 h`, `302` valid queries, compact store = `920.9 MB` = `183.0 MB/hr`; ingest `14,197.6 s` on the 35 held-out clips = `~0.8–1.1×` real-time):
- Store-only (`0` MP4 reads, `0.593 s/query`): `tAP@0.25 = 0.0692` (`dev15=0.1221`, `heldout35=0.0554`), `Success = 22.52%`, `SearchEff = 92.60%`.

---

## 4. Amortized Cost, Storage Policy, and Root-Cause Fixes Recorded

1. **Ingest Throughput (`v1` `~0.8–1.1×` -> `v3` `~1.7–3×` real-time, `O(1)` per minute):** Vectorized GPU preprocessing + FP16 autocast (`embedder.py`), FFmpeg `cap.grab()` skipping (`sources.py`), hysteresis `evict_to` capping (`capsules.py`), and single-pass post-NMS proposal descriptors (`spore_perceiver.py`) eliminated quadratic matching growth (`4-min` `5726971c`: `112.27s` escalating `21.3s->32.1s/min` -> `95.79s` flat `20.8–23.1s/min`; `nlq_dev6` 6×8-min clips: `50m 05s` -> `27m 55s`; Aria `45s`: `28.05s` -> `15.0–16.1s`). Because remaining CPU decode + MediaPipe (~1 GPU-min per 2 video-min) is still slower than lightweight always-on mobile capture, we frame SPORE as **offline/batched ingest, query-time sparse** until 360p/uniform VQ2D routing or NVDEC removes CPU decode overhead.
2. **Rolling Storage Footprint:** `183.0 MB/hr` (`3.4×` smaller than `~615 MB/hr` 1080p MP4) makes dense bytes **queryable** via `index.json` + lazy JPEGs (`~209 KB/query`), but unbounded 24/7 retention still totals `~4.4 GB/day`; production deployments require a rolling TTL/eviction window rather than infinite retention.
3. **Bugs Discovered on `dev15`:** `clip_fps=5.0` vs `.mp4` `30.0` fps; sliding-window `deduped[:48]` truncation + `prefer_latest` tail prior; `add_context` FIFO deletion erasing `t=0..159 s` on 8-min clips (fixed with densest-interior-gap eviction); OpenCLIP `6/12` patch misses fixed with `vit_small_patch14_dinov2.lvd142m` + intra-query `score_z`.
