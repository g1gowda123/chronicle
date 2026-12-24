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

| Metric | SPORE-5 (`v3`, `95% CI`) | Uniform-OpenCLIP-zNMS (`95% CI`) | Raw-Uniform-5 (`95% CI`) | Delta: `SPORE - RawUnif` (`95% CI`) | Delta: `SPORE - UnifCLIP` (`95% CI`) |
|---|---:|---:|---:|---:|---:|
| **VLM Point-Hit** (`±1.5 s` tol, primary) | **0.0864** `[0.0597, 0.1130]` | **0.1198** | 0.0279 `[0.0111, 0.0457]` | **`+0.0585`** `[+0.0314, +0.0858]` (`28/7`) | `-0.0334` `[-0.0710, +0.0028]` (`16/28`) |
| **VLM `R@1, tIoU >= 0.3`** (`±2s` fallback) | **0.0446** `[0.0282, 0.0616]` | **0.0446** | 0.0056 `[0.0000, 0.0172]` | **`+0.0390`** `[+0.0198, +0.0580]` (`16/2`) | `0.0000` `[-0.0225, +0.0233]` (`11/11`) |
| **VLM `R@1, tIoU >= 0.3`** (`dev6`-derived `±4s` fallback) | 0.0529 | **0.0641** | — | — | `-0.0111` `[-0.0372, +0.0143]` (`13/17`) |
| **VLM `R@1, tIoU >= 0.5`** | **0.0195** `[0.0057, 0.0355]` | **0.0195** | 0.0000 `[0.0000, 0.0000]` | **`+0.0195`** `[+0.0057, +0.0355]` (`7/0`) | `0.0000` `[-0.0209, +0.0226]` (`7/7`) |
| **Retrieval `Any-Hit@5`** | **0.2702** `[0.2117, 0.3261]` | **0.3008** | 0.1226 `[0.0881, 0.1543]` | **`+0.1476`** `[+0.0838, +0.2131]` (`77/24`) | `-0.0306` `[-0.0896, +0.0256]` (`34/45`) |
| **Retrieval `Rank-1 Hit`** | **0.0975** `[0.0669, 0.1282]` | **0.1142** | 0.0306 `[0.0144, 0.0483]` | **`+0.0669`** `[+0.0377, +0.0951]` (`33/9`) | `-0.0167` `[-0.0493, +0.0174]` |
| **Retrieval `R@5, tIoU >= 0.3`** | **0.1170** `[0.0805, 0.1563]` | **0.1198** | 0.0223 `[0.0083, 0.0386]` | **`+0.0947`** `[+0.0557, +0.1369]` (`41/7`) | `-0.0028` `[-0.0474, +0.0440]` |

- **Retrieval-to-VLM Boundary Cliff Diagnostic:** Comparing apples-to-apples (`Retrieval R@5, tIoU>=0.3` → `VLM R@1, tIoU>=0.3`), SPORE drops `0.1170 → 0.0446` (`2.6×`), Uniform-OpenCLIP-zNMS drops `0.1198 → 0.0446` (`2.7×`), and Raw-Uniform drops `0.0223 → 0.0056` (`4.0×`). On `nlq_dev6`, `Qwen2.5-VL-3B` emitted a single point timestamp on `88/89` queries (`15/40` correct among `Any-Hit@5` hits), triggering `_parse_vlm_span`'s fixed `±2.0s` fallback box; widening that fallback to `±4.0s` on `dev6` (where GT median is `4.83 s`, mean `14.75 s`) lifted `dev6` `VLM R@1@0.3` from `0.0899 → 0.1236` (`0.0446 → 0.0529` SPORE / `0.0641` Uniform-OpenCLIP on `heldout24`, zero extra VLM tokens).
- **`v3` vs. `v1` baseline on `nlq_heldout24`:** Causal intra-clip z-normalized dual-channel fusion (`nlq_dev6`-designed, gated on `span > 90 s` and `>= 12` scenes) lifted `Retrieval Any-Hit@5` from `0.1922` (`v1`) to **`0.2702` (`v3`)** (**`+7.80 pp`, `95% CI [+3.19, +11.96]`**, `disc 47/19`) and `VLM R@1 (tIoU>=0.3)` from `0.0390` to **`0.0446`** (with `v1` VLM Point-Hit `0.0919` -> `0.0864`, null `delta -0.0056 [-0.0316, +0.0201]`), while vectorizing query scoring **`2.3×`** (`0.1647 s` -> **`0.0706 s/query`**).
- `nlq_dev6` (`n=89`): `Retrieval Any-Hit@5` `0.2584 -> 0.4494` (`Rank-1`: `0.0899 -> 0.1798`), `VLM Point-Hit` `0.1348 -> 0.1685` (vs `0.0674` uniform), `VLM R@1 tIoU>=0.3` `0.0787 -> 0.0899` (vs `0.0337`), `0.0767 s/query`.
- Query-time NLQ latency (`nlq_heldout24` `v3`): SPORE retrieval **`0.0706 s/query`** (`206.1 KB/query`), VLM pass `1.473 s/query` (`Uniform` cached identical 5-frame clip sheets via Ollama prefix KV cache at `0.232 s/query`; `218.9 KB/query`; `Uniform-OpenCLIP-zNMS` VLM pass `1.742 s/query`).

### 2.2 `nlq_heldout24` Equal-Budget Retrieval Baselines & Component Ablations (`n = 359`, `k = 5` & `k = 1..16`)

Evaluated over equal frame budgets (`N = len(store.contexts)`, `400` frames/clip at `640 px` JPEG `q=82`, CUDA FP16 `OpenCLIP ViT-B-32`) via [`scripts/eval_nlq_baselines.py`](../../scripts/eval_nlq_baselines.py):

| Method (`k=5`, `n=359`) | `Any-Hit@5` | `Rank-1 Hit` | `R@5 (tIoU>=0.3)` | Paired Delta vs. `SPORE v3` (`Any-Hit@5`, `95% CI`) |
|---|---:|---:|---:|---:|
| `Raw-Uniform` (raw `.mp4` midpoints) | 0.1226 | 0.0306 | 0.0223 | **`+0.1476`** `[+0.0806, +0.2152]` (`77/24`) |
| `Store-Uniform` (uniform index over stored contexts) | 0.1532 | 0.0474 | 0.0529 | **`+0.1170`** `[+0.0191, +0.2047]` (`80/38`) |
| `Uniform-OpenCLIP` (`AKS`, CVPR 2025) | 0.2563 | 0.1253 | 0.0891 | `+0.0139` `[-0.0327, +0.0612]` (`43/38`) |
| `Uniform-OpenCLIP` (`Raw Top-k`) | 0.2702 | 0.1253 | 0.1031 | `0.0000` `[-0.0466, +0.0469]` (`36/36`) |
| `Uniform-OpenCLIP` (`+ Episode NMS`) | 0.2841 | 0.1253 | 0.1003 | `-0.0139` `[-0.0639, +0.0348]` (`36/41`) |
| **`Uniform-OpenCLIP` (`+ z-norm + Episode NMS`)** | **0.3008** | 0.1142 | **0.1198** | `-0.0306` `[-0.0896, +0.0256]` (`34/45`) |
| `SPORE Capsule-Only` (`ObjectCapsule` only) | 0.1978 | 0.0696 | 0.0669 | **`+0.0724`** `[+0.0274, +0.1180]` (`44/18`) |
| `SPORE Scene-Only` (`SceneCapsule` only, 0 capsules) | 0.2758 | 0.0919 | 0.1086 | `-0.0056` `[-0.0353, +0.0237]` (`19/21`) |
| **`SPORE v3`** (`SceneCapsule + ObjectCapsule` z-fusion) | 0.2702 | 0.0975 | 0.1170 | — |

- **Critical NLQ Ablation Finding (Parallels the VQ2D Gating Falsification):** Just as MediaPipe+affine gating tied uniform on VQ2D (`-0.0019`), **`SPORE v3` ties plain Uniform-FPS OpenCLIP (`-3.06 pp [-8.96, +2.56]` vs `Uniform-OpenCLIP-zNMS`; `0.00 pp [-4.66, +4.69]` vs `Raw Top-k`) and `SceneCapsule`-only (`-0.56 pp [-3.53, +2.37]`) on NLQ**. Meanwhile, `Store-Uniform` isolates ranking on the held-out store (`0.1532 -> 0.2702`, `+11.70 pp`), though `Store-Uniform` vs `Raw-Uniform` flips sign across splits (`0.1124` vs `0.2247` on `dev6`; `0.1532` vs `0.1226` on `heldout24`). Thus the entire NLQ retrieval gain comes from **OpenCLIP frame embeddings + z-normalized query/term fusion + adaptive episode NMS**, not from MediaPipe gating or saliency-proposal capsules.

### 2.3 `nlq_heldout24` Retrieval Pareto Sweep (`k = 1..16`, `n = 359`)

| $k$ | `SPORE v3` `Any-Hit` (`v1`) | `SPORE Scene-Only` | `Uniform-OpenCLIP-zNMS` | `Uniform-OpenCLIP-AKS` | `Raw-Uniform` |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.0975 (`0.0780`) | 0.0919 | 0.1142 | **0.1253** | 0.0139 |
| 2 | 0.1643 (`0.1086`) | 0.1616 | 0.1616 | **0.1671** | 0.0334 |
| 4 | 0.2423 (`0.1671`) | 0.2479 | **0.2563** | 0.2312 | 0.1003 |
| 5 | 0.2702 (`0.1922`) | 0.2758 | **0.3008** | 0.2563 | 0.1226 |
| 8 | 0.3538 (`0.2646`) | **0.3844** | **0.3844** | 0.3120 | 0.1950 |
| 12 | 0.4262 (`0.3565`) | **0.4485** | 0.4373 | 0.3900 | 0.2618 |
| 16 | 0.4819 (`0.4429`) | **0.4958** | 0.4847 | 0.4568 | 0.3370 |

At `k=5` (`206.1 KB`), `SPORE v3` (`0.2702`) beats `Raw-Uniform k=12` (`0.2618`, `515.3 KB`, **60% fewer evidence bytes than unindexed uniform sampling**), while `Uniform-OpenCLIP-zNMS` (`0.3008`) and `SPORE Scene-Only` (`0.2758`) achieve equal or higher recall without saliency-crop overhead.

### 2.4 Pre-Registered Uniform-Index Encoder Upgrade (`dev6` → `heldout24`, Zero Ego4D Training)

Having established that frame-level retrieval + z-norm + episode NMS drives NLQ accuracy, we tested swapping `OpenCLIP ViT-B-32` (`laion2b`, 512-D) for web-pretrained `ViT-B-16-SigLIP2` (`webli`, 768-D) and Meta’s `PE-Core-B-16` (`meta`, 1024-D; research-licensed) over the **identical `400` uniform frames/clip** (`640 px` JPEG `q=82`) via [`scripts/eval_nlq_encoders_dev6.py`](../../scripts/eval_nlq_encoders_dev6.py) and [`scripts/eval_nlq_encoders_heldout.py`](../../scripts/eval_nlq_encoders_heldout.py):

- **`nlq_dev6` (`n=89`, 6 clips, exploratory design split; no CIs) Selection & Smoothing Trade-off:** `ViT-B-32` (`0.3820` `Any-Hit@5`, `0.1461` `R1`) → `ViT-B-16-SigLIP2` (**`0.4719`**, `0.2135` `R1`, Rank-1 interval proxy `±4s` `0.1348`) → `PE-Core-B-16` (**`0.5169`**, `0.2360` `R@5@0.3`). Temporal 1D smoothing reduced `Any-Hit@5` across all three encoders (`0.382→0.348`, `0.472→0.449`, `0.517→0.449`) while nudging `R@5@0.3` up on `ViT-B-32` (`0.1461→0.1685`) and `SigLIP2` (`0.2135→0.2247`); we froze unsmoothed `znms` before evaluating `heldout24` (note `fusion_siglip2_pecore` below is **exploratory** because `dev6` ran only its smoothed variant).
- **`nlq_heldout24` (`n=359`, 24 unseen clips, `3.15 h` decoded in `337.1 s`; 95% CIs at `k=5`, point estimates at `k=1..16`):**

| Encoder (`~0.83 fps`, `znms`) | GPU Encode (24 clips) | `Any-Hit@5` | `Rank-1 Hit` | `R@5@0.3` | Rank-1 Interval Proxy (`tIoU>=0.3`, `±4s` / `curve`) | `Any-Hit@16` | Delta vs. `ViT-B-32` (`Any-Hit@5`, `95% CI`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ViT-B-32` (`laion2b`, `open_clip` prep) | 41.34 s | 0.3008 | 0.1337 | 0.1198 | 0.0780 / 0.0641 | 0.5070 | — |
| `ViT-B-16-SigLIP2` (`webli`, 768-D) | 48.12 s | **0.3649** | 0.1365 | 0.1560 | **0.0864 / 0.0808** | 0.5487 | **`+0.0641`** `[+0.0203, +0.1080]` |
| **`PE-Core-B-16` (`meta`, 1024-D)** | **46.77 s** | **0.4150** | **0.1699** | **0.1727** | 0.0836 / 0.0641 | **0.5961** | **`+0.1142`** `[+0.0582, +0.1749]` |
| *`SigLIP2 + PE-Core` (exploratory 50/50 z-fusion)* | — | *0.4123* | *0.1560* | *0.1838* | *0.0836 / 0.0696* | *0.6017* | *`+0.1114` `[+0.0531, +0.1714]`* |

At **`~29.5×` real-time** total decode + encode (`383.9 s` for `3.15 h` of video) and `1.79 GB` VRAM, `PE-Core-B-16` lifts `Any-Hit@5` by **`+11.42 pp`** over `ViT-B-32` (`+14.48 pp` over `SPORE v3` `0.2702`), reaches **`49.30%`** at `k=8` and **`59.61%`** at `k=16` (`60.17%` exploratory fusion), and yields a retrieval-peak `Rank-1 Hit` (`0.1699`) and `±4s` interval proxy (`0.0836`) exceeding the earlier `ViT-B-32 + Qwen2.5-VL-3B` numbers (`0.0864–0.1198` / `0.0446`). Note that wider embeddings (`768-D` / `1024-D`) increase frame-embedding bytes `1.5×–2×` (`~0.8 MiB/clip` raw FP16 at 400 frames), and `PE-Core` commercial licensing remains to be checked.

### 2.5 End-to-End VLM Reader & CVPR-2026 Visual-Continuity Grounding (`dev6` → `heldout24`, `PE-Core-B-16`)

To separate the **reader leak** (`P(VLM hit | ret_any_hit) = 0.3889` on `ViT-B-32`) from the **±2 s interval-box leak**, we ablated contact-sheet layouts (`r0`–`r7`, [`scripts/eval_nlq_vlm_reader_ablation.py`](../../scripts/eval_nlq_vlm_reader_ablation.py)) and intra-modal visual continuity using fixed pre-registered constants (`vis_otsu`: local `±30 s` Otsu bimodal split over `PE-Core` visual cosine similarity with 13-point quantile grid, `min_half_s=2.0`, `max_half_s=18.0`, cap `0.97`, selected on `dev6` inspired by CVPRW 2026 *"Towards Robust Zero-Shot Video Temporal Grounding"*) on `nlq_dev6` (`n=89`) before evaluating pre-registered arms on `nlq_heldout24` (`n=359`):

- **`nlq_dev6` (`n=89`) Reader & Layout Ablation:** Status-quo `r0` (`256×192`, location prompt) scored `P(hit | any)=0.3478`, `hit=0.1798`, `R@1@0.3 (pm2s)=0.0787`. Reversed-order `r4` dropped to `0.1124` (`P=0.2174`), showing real position bias toward `#1` combined with partial visual tracking (`#2`→`#4`), while 5-call per-frame `r3b` suffered `86.5%` threshold abstention (`0.1685` unthresholded). A clean `384×288` `#1..#5` prompt (`r2`) + PE-Core Rank-1 fallback on `20.2%` abstentions reached `0.2135` Point-Hit and `0.1461` `vis035` / `0.1348` `vis_otsu` (`0.1236` `pm2s`).
- **`nlq_heldout24` (`n=359`, 24 clips, cluster bootstrap `B=10,000`) Pre-Registered Confirmation:**

| System over `PE-Core-B-16` (`400` frames, `k=5`) | Point-Hit | `P(hit \| ret_any)` | `R@1@0.3` (`±2s` vs `vis_otsu`) | `R@1@0.5` (`±2s` vs `vis_otsu`) | VLM Lat. | Paired `vis_otsu` vs `SPORE v3` / `ViT-B-32+VLM` (`R@1@0.3`) |
|---|---:|---:|---:|---:|---:|---:|
| **`PE-Core` Rank-1 (zero VLM, `vis_otsu`)** | **0.1699** | — | `0.0529` / `0.0808` | `—` / `0.0446` | **0.000 s** | **`+3.62 pp`** `[+0.57, +6.57]` / `[+0.27, +7.20]` |
| `PE-Core + Qwen r0` (`256×192`, legacy prompt) | 0.1560 | 0.3758 | `0.0585` / `0.0752` | `0.0251` / `0.0446` | 1.808 s | `+1.39 pp` (`±2s`) / `+3.06 pp` (`vis_otsu`) |
| **`PE-Core + Qwen r2_clean_384_fb` (`384×288`, `#n` + R1 fb)** | 0.1504 | 0.3624 | `0.0557` / **`0.0864`** | `0.0251` / **`0.0501`** | 1.540 s | **`+4.18 pp`** `[+1.09, +7.71]` / `[+0.28, +8.38]` |

Three crisp conclusions emerge from the unseen `heldout24` test:
1. **Encoder upgrade transferred (`+3.62` to `+6.96 pp` Point-Hit):** Replacing `ViT-B-32` (`0.1198`) or `SPORE v3` (`0.0864`) with `PE-Core-B-16` under the *exact unchanged* VLM protocol (`r0`) lifts Point-Hit to `0.1560` (`+6.96 pp [+2.88, +11.17]` vs `SPORE v3`). Note on provenance: `eval_nlq_baselines.py` (`unif_clip_znms` `r1_hit=0.1142`) uses `OpenClipEmbedder`'s fast CUDA resize + FP32 text encoding, whereas `eval_nlq_encoders_heldout.py` (`clip_b32` `r1_hit=0.1337`) uses Pillow `preprocess` + FP16 text autocast (`any_hit@5=0.3008` identical).
2. **Loose vs. Strict Boundary Separation (`±4 s` vs. `vis_otsu`):** At `tIoU>=0.3`, a **fixed `±4 s` box** recovers virtually all of the `R@1@0.3` jump over `±2 s` (`0.0529 -> 0.0836` on zero-VLM Rank-1; `0.0585 -> 0.0752` on `r0`; `0.0557 -> 0.0752` on `r2fb`), and pre-registered `vis_otsu` (`local_window_s=30`, `min_half_s=2`, `max_half_s=18`, 13-point grid, cap `0.97`, selected on `dev6`) is **not significantly different from `±4 s`** at `tIoU>=0.3` (`r0` `+0.00 pp [-2.66, +2.90]`, `r2fb` `+1.11 pp [-0.28, +2.64]`, `r1` `-0.28 pp [-2.91, +2.27]`). At stricter **`tIoU>=0.5`**, however, `vis_otsu` beats fixed `±4 s` on zero-VLM Rank-1 (`0.0446` vs `0.0251`, **`+1.95 pp [+0.29, +3.45]`**, `disc=11/4`) while remaining smaller on `r0`/`r2fb` (`+1.67 pp` / `+1.11 pp`). Query-time `PE-Core-B-16` (`5.95 MiB/hr` raw FP16 vs `2.98 MiB/hr` for `ViT-B-32`, `29.55×` real-time across `11,343.2 s` total duration) + `vis_otsu` CPU scoring averages **`8.25 ms/query`**.
3. **3B Contact-Sheet Reader Falsification vs Zero-VLM Rank-1:** On `heldout24`, `384×288` tile rendering + de-conflicted `#n` prompting did *not* lift `P(hit | ret_any)` (`0.3758 -> 0.3624`, `-0.56 pp [-3.75, +2.47]`), and adding `Qwen2.5-VL-3B` (`1.54 s/q`) tied zero-VLM `PE-Core Rank-1 + vis_otsu` within noise (`-1.95 pp [-6.23, +2.36]` Hit; `+0.56 pp [-2.30, +3.41]` `R@1@0.3`).

### 2.6 Stage-2 Query-Conditioned `PE-Core-L-14-336` Reranking (`dev6` → `heldout24`, Zero VLM)

Because `PE-Core-B-16` puts an answer frame inside Top-5 (`0.4150` FP32 / `0.4095` FP16 cache) and Top-16 (`0.5961`, `R@16@0.3 = 0.3259`) far more often than Rank-1 (`0.1699`), we tested **query-conditioned Stage-2 reranking** on `nlq_dev6` (`n=89`) before running **`k5_pe_l14_plus_b16`** as our `dev6`-selected primary Stage-2 variant (chosen among 5 evaluated Stage-2 variants) on unseen **`nlq_heldout24` (`n=359`, 24 clips)** alongside exploratory `k=5`/`k=16` comparisons:

- **`nlq_dev6` (`n=89`) Selection ([`scripts/eval_nlq_rerank_dev6.py`](../../scripts/eval_nlq_rerank_dev6.py)):** Over `PE-Core-B-16` (`r1_hit=0.1910`), **`k5_pe_l14_plus_b16`** achieved the highest `Rank-1 Hit` (`0.2584`, `r1_pm4@0.3 = 0.1348`, `vis_otsu@0.5 = 0.1124`) among 5-crop `PE-Core-B-16` (`0.2022`), `ViT-L-16-SigLIP2-384` (`0.2135–0.2247`, `3.29 GiB` VRAM), and `PE-Core-L-14-336` variants (`0.2360–0.2584`, `2.50 GiB` VRAM), so `k5_pe_l14_plus_b16` was selected as primary (`k16` variants retained as exploratory secondary comparisons).
- **Measured End-to-End Single-Query Latency, NVMe `btrfs` Archive Mode B Accuracy & Knee Sweep (`48`-query sample):** Stage-2 requires raw pixels at query time for the `k` candidates, giving two deployment modes over `400` uniform frames/clip (`5.95 MiB/hr` FP16 `PE-Core-B-16` index):
  - **Mode A (Index-only at rest, prior single-run `.mp4` seek protocol; no explicit warmup/interleaving/page-cache control):** `0` extra stored frame bytes (`5.95 MiB/hr`), prior single-run estimate **`0.696 s/query` at `k=5`** (`0.003 s` CPU + `0.529 s` MP4 seek/decode + `0.164 s` `PE-L14` GPU; ~`2.2×` faster than `1.540 s/q` 3B VLM), and **`2.118 s/query` at `k=16`** (`1.567 s` seek + `0.548 s` GPU + `0.004 s` CPU; slower than the VLM).
  - **Mode B (Measured NVMe `btrfs` compressed archive, `0` MP4 seeks; `3×` interleaved repeats after GPU/codec warmup; [`scripts/eval_nlq_mode_b_archive.py`](../../scripts/eval_nlq_mode_b_archive.py)):** Writing the `3,043` unique union candidate frames (`42.28 KB` mean `640 px JPEG q=82` and `21.44 KB` mean `WebP q=70` over those `3,043` candidate frames; prior `2,985`-frame run `42.24 / 21.42 KB`; extrapolated to all `9,600` frames -> est. `125.8 MiB/hr` JPEG / `63.8 MiB/hr` WebP archive, `131.8 / 69.8 MiB/hr` total w/ `5.95` index) replaces MP4 seeks with NVMe file reads + `cv2.imdecode`:
    - *NVMe OS page-cache-dropped (`POSIX_FADV_DONTNEED` on `fsync`'d files) vs warm page-cache latency (`48`-query interleaved medians; Stage-2 GPU includes `L14` query text encode; uses precomputed `B16` text embeddings — adding the `8.25 ms` Stage-1 `B16` text+CPU gives `~0.163 s/q` at `k=5`; excludes model load, archive write, and unique candidate pre-encode):* `JPEG q=82` takes **`0.1551 s/q` cold (`0.1515 s/q` warm)** at `k=5` (`7.4 ms` cold / `3.9 ms` warm read+decode + `144.8 ms` GPU), **`0.2534 s/q` cold (`0.2486 s/q` warm)** at `k=8` (`11.0 ms` cold), and **`0.5266 s/q` cold (`0.5188 s/q` warm)** at `k=16` (`20.3 ms` cold). `WebP q=70` has a slightly higher median E2E and ~`2×` slower read+decode across every `k` (`13.8 ms` cold / `10.2 ms` warm at `k=5` -> `0.1600 s/q` cold / `0.1565 s/q` warm; `0.2588 s/q` at `k=8`; `0.5481 s/q` at `k=16`).
    - *Full Mode B accuracy (`n=359`, all rows persisted):* Under `JPEG q=82`, primary `k5_plus_b16` scores `0.4095 / 0.2173 / 0.1058 (±4s) / 0.1058 (otsu) / 0.0529 (otsu@0.5)` (`-1.39 pp [-3.16, 0.00]` Hit, `disc 0/5`, and `-0.84 pp [-1.80, 0.00]` `otsu@0.3` vs MP4); `WebP q=70` (`0.4095 / 0.2145 / 0.1142 / 0.1114 / 0.0585`) matches `JPEG q=82` within noise (`-0.28 pp [-2.82, +2.56]` Hit, `+0.56 pp [-1.10, +2.74]` `otsu@0.3`, `+0.56 pp [0.00, +1.42]` `otsu@0.5` `disc 2/0` touching zero) at ~half the archive bytes. Within the exploratory `JPEG q=82` `k=5..16` sweep, **`k8_plus_b16`** is the empirical knee (`0.253 s/q` cold NVMe): `Any-Hit@5 = 0.4429` (`+3.34 pp [+1.38, +5.36]` vs `k=5`, `21/9`), `Rank-1 Hit = 0.2284` (`+1.11 pp [+0.27, +2.24]` vs `k=5`; `-0.28 pp [-2.02, +1.19]` NS vs MP4 `k=5`), and `otsu@0.3 = 0.1142` (`0.00 pp [-1.14, +1.12]` NS vs MP4 `k=5`), plateauing at `k=12/16` (`0.2256 / 0.2228`). Exploratory `k16_l14` (`JPEG q=82`, `0.527 s/q` cold NVMe) gives point estimates `0.4457 / 0.2256 / 0.1393 (±4s) / 0.1226 (otsu@0.3) / 0.0864 (otsu@0.5)` (`+1.67 pp [-0.28, +3.58]` `pm4@0.3` and `+1.39 pp [0.00, +2.99]` `otsu@0.5` vs MP4 `k16_pe_l14`, both NS / touching zero).
- **`nlq_heldout24` (`n=359`, [`scripts/eval_nlq_rerank_heldout.py`](../../scripts/eval_nlq_rerank_heldout.py); per-query rows & CIs persisted):**

| Variant (`nlq_heldout24`, `n=359`, Mode A MP4 pixels*) | Mode A (single-run) / Mode B (`JPEG q82` cold cache) (`s/q`) | `Any-Hit@5` (`@16`) | `Rank-1 Hit` | `R@1@0.3` (`±4s` / `otsu`) | `R@1@0.5` (`±4s` / `otsu`) | Paired Delta vs `PE-B16` (`FP16 cache`) & References (`95% CI`) |
|---|---:|---:|---:|---:|---:|---|
| `baseline_pe_b16` (FP16 cache ref) | `0.008 s` CPU | 0.4095 (0.5961) | 0.1699 | 0.0836 / 0.0808 | 0.0251 / 0.0446 | FP32 ref `Any-Hit@5=0.4150` (`+1.95 pp [+0.29, +3.45]` `otsu−±4s@0.5`) |
| **`k5_pe_l14_plus_b16` (`dev6` primary)** | **0.696 s / 0.155 s** | 0.4095 | **0.2312** | **0.1170 / 0.1142** | 0.0362 / **0.0557** | **`+6.13 pp [+2.83, +9.57]`** Hit (`28/6`), **`+3.34 pp [+1.70, +5.04]`** `otsu@0.3` (`+6.96 pp` vs `SPORE v3+VLM (±2s)`) |
| *`k5_pe_l14` (Exploratory)* | 0.696 s / 0.155 s | 0.4095 | 0.2089 | 0.1114 / 0.1086 | 0.0390 / 0.0557 | `+3.90 pp [-0.57, +8.31]` Hit (`-2.23 pp` vs primary, NS) |
| *`k16_pe_l14` (Exploratory)* | 2.118 s / 0.527 s | 0.4401 | 0.2145 | 0.1226 / 0.1226 | 0.0529 / 0.0724 | `+4.46 pp [-0.28, +9.09]` Hit, `+4.18 pp [+1.18, +7.02]` `otsu@0.3` (`+0.84 pp` `otsu@0.3` vs primary, NS; `+3.62 pp [+1.43, +5.85]` vs `r2fb` VLM) |
| *`k16_pe_l14_plus_b16` (Exploratory)* | 2.118 s / 0.527 s | 0.4485 | 0.2312 | 0.1198 / 0.1086 | 0.0418 / 0.0585 | `+3.90 pp [+0.27, +7.71]` `Any-Hit@5` vs primary; `0.00 pp` Hit, `-0.56 pp` `otsu@0.3` vs primary |

*\*Table accuracy columns use Mode A (source `.mp4` frames); Mode B `k=5` achieves `0.2173 Hit / 0.1058 otsu@0.3` (`JPEG q=82`) and `0.2145 / 0.1114` (`WebP q=70`). Mode A timing is from the prior single-run protocol (non-matched to Mode B's `3×` interleaved repeats); adding the excluded `8.25 ms` Stage-1 `B16` step gives `~0.163 s/q` Stage-1+2 cold cache for `k5` JPEG.*

Under Mode A (source `.mp4` pixels, prior single-run `0.696 s/q` estimate), our `dev6`-selected primary **`k5_pe_l14_plus_b16`** improves `Rank-1 Hit` (`0.1699 -> 0.2312`, **`+6.13 pp [+2.83, +9.57]`**, `disc 28/6`; **`+8.08 pp [+2.75, +13.87]`** vs `r2fb` VLM) and `R@1@0.3` (`0.1170` `±4s` / `0.1142` `otsu`, **`+6.96 pp [+3.48, +10.61]`** vs `SPORE v3+VLM (±2 s)`). Under Mode B NVMe OS-cache-dropped reads, `k5` achieves **`0.155 s/q`** (`JPEG q=82`, `0.2173` Hit / `0.1058` `otsu@0.3`) or **`0.160 s/q`** (`WebP q=70`, `0.2145` / `0.1114`), and exploratory `k=8` (`JPEG q=82`, **`0.253 s/q`**) is **statistically indistinguishable from Mode A `k=5` on `Rank-1 Hit` (`-0.28 pp [-2.02, +1.19]`) and `vis_otsu@0.3` (`0.00 pp [-1.14, +1.12]`) while beating it on `Any-Hit@5` (`+3.34 pp [+1.38, +5.36]`)**. For `vis_otsu - ±4s`, differences at `tIoU>=0.3` are non-significant (`-1.11` to `+0.00 pp`), while at `tIoU>=0.5` `vis_otsu` significantly beats `±4s` on `baseline_pe_b16` (`+1.95 pp [+0.29, +3.45]`) and primary `k5_pe_l14_plus_b16` (`+1.95 pp [+0.28, +3.68]`), remaining non-significant on the three exploratory Stage-2 variants (`k5_pe_l14`: `+1.67 pp [-0.27, +3.60]`; `k16_pe_l14`: `+1.95 pp [0.00, +3.92]`; `k16_pe_l14_plus_b16`: `+1.67 pp [-0.29, +3.39]`).

### 2.7 Dense `PE-Core-L-14-336` Confirmatory Run (`dev6` → `heldout24`, Zero JPEGs, Zero MP4 Seeks)

Because `PE-Core-L-14-336` outputs the exact same `1024-D` embedding dimension (`5.95 MiB/hr` raw FP16 across `400` uniform frames/clip) as `PE-Core-B-16`, indexing directly with `PE-Core-L-14-336` — trading heavier ingest cost (**`17.93×` real-time total** = `340.07 s` decode + `292.73 s` encode across `11,343.2 s`, `38.75×` encode-only, **`3,465.2 MB` peak VRAM** vs `PE-Core-B-16`'s `~29.55×` rt) for identical `5.95 MiB/hr` bytes — eliminates both Mode A MP4 seeks and Mode B JPEG storage while dropping query latency to **`8.80 ms/q` warm** (`6.14 ms` text encode + `2.66 ms` CPU NMS/Otsu; `426.55 ms` cold text encode). Pre-registered single-shot in [`runs/nlq/nlq_heldout24_dense_l14_freeze.json`](../../runs/nlq/nlq_heldout24_dense_l14_freeze.json) (`script_sha256_16: 48b713690e359219`, [`scripts/eval_nlq_dense_l14_heldout.py`](../../scripts/eval_nlq_dense_l14_heldout.py); `24`-clip subset, not full `nlq_val`):

| Variant (`nlq_heldout24`, `n=359`, `400` FP16 frames) | Query Lat. / Storage | `Any-Hit@5` (`@16` / `@32`) | `Rank-1 Hit` | `R@1@0.3` | `R@1@0.5` | Paired Delta (`95% CI`) |
|---|---|---:|---:|---:|---:|---|
| *`dense_l14_adapt50` (`dev6` primary, superseded)* | `8.80 ms` / `5.95 MiB/hr` | 0.4763 (0.6713 / 0.7382) | 0.2284 | 0.1309 | 0.0780 | vs `otsu30`: `-0.28 pp [-1.18, +0.56]` `0.3` (`1/2`), `-0.28 pp` `0.5` |
| **`dense_l14_otsu30` (`vis_otsu_30_18`, fallback kept)** | **`8.80 ms` / `5.95 MiB/hr`** | **0.4763** (0.6713 / 0.7382) | **0.2284** | **0.1337** (`±4s 0.1365`) | **0.0808** (`±4s 0.0669`) | vs `k5_pe_l14+b16`: **`+6.69 pp [+1.36, +12.26]`** `Any5`, `-0.28 pp` `Hit` (NS), `+1.95 pp [-1.18, +5.46]` `0.3` (NS), **`+2.51 pp [+0.28, +5.06]`** `0.5` (`16/7`) |
| `dense_l14_pm4` (`±4s` ref) | `~8 ms` / `5.95 MiB/hr` | 0.4763 | 0.2284 | 0.1365 | 0.0669 | `±4s` edges `otsu30` by `+0.28 pp` at `@0.3`; `otsu30` leads by `+1.39 pp` at `@0.5` |
| `dense_b16_otsu30` | `8.25 ms` / `5.95 MiB/hr` | 0.4095 | 0.1699 | 0.0808 | 0.0446 | `otsu30−b16`: **`+5.85 pp [+1.14, +10.77]`** `Hit` (`50/29`), **`+5.29 pp [+1.45, +9.30]`** `0.3` (`29/10`), **`+3.62 pp [+0.82, +6.84]`** `0.5` (`20/7`) |
| `k5_pe_l14_plus_b16` (Stage-2 Mode A) | `0.696 s` / `5.95 MiB/hr` | 0.4095 | 0.2312 | 0.1142 | 0.0557 | `otsu30−v3_vlm`: **`+14.21 pp [+9.33, +19.54]`** `Hit` (`67/16`), **`+8.91 pp [+4.57, +13.81]`** `0.3` (`40/8`), **`+6.13 pp [+2.59, +9.83]`** `0.5` |

- **Interpretation & Pre-Registered Fallback Provenance:** Same-pipeline `PE-Core-L-14-336` beats `PE-Core-B-16` significantly across every retrieval and IoU metric, whereas against the prior Stage-2 `k5_pe_l14_plus_b16` primary it does **not** jump `Rank-1 Hit` (`0.2284` vs `0.2312`, `-0.28 pp` NS) or `R@1@0.3` (`+1.95 pp [-1.18, +5.46]` NS) — instead trading a tied Rank-1 for large `Any-Hit@5` (`+6.69 pp`) and strict `R@1@0.5` (`+2.51 pp`) gains while eliminating the `131.8 MiB/hr` pixel cache and `.mp4` seeks. Because `dev6`-selected `adaptive_med_050` lost by `1` query to simpler `vis_otsu_30_18` (`-0.28 pp [-1.18, +0.56]`; oracle `0.6880` vs `0.7131` `@0.3`), **`dense_l14_otsu30` replaces it strictly via our pre-registered simplification rule (zero held-out retuning)**.
- **Ceilings & Official-Val Provenance Note:** `400` uniform frames on `nlq_heldout24` cover GT exact `0.9610` (`tol15 = 1.0000`); NMS `Any-Hit@k`: `0.2284@1`, `0.4763@5`, `0.5571@8`, `0.6713@16`, `0.7382@32`, `0.8635@64`, `0.9638@128`, `1.0000@256`; oracle-anchor `otsu30`: `0.7131 R@0.3 / 0.4903 R@0.5` (`+44.3 pp` `@16` / `+51.0 pp` `@32` Rank-1 headroom). Canonical local Ego4D v2.0 `nlq_val.json` (`version: 2.0`, `date: 230105`) contains `303` videos / `415` clips / `4,554` total (`4,552` non-empty) queries (`30` clips already local, `385` clips across `282` videos remaining); external full-val numbers (`LTE 28.75%` citing `5,462` queries, `OSGNet 32.56%`) remain `full-val, protocol-reconcile-pending`.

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

**Conclusion from this falsification test:** On VQ2D (arbitrary resting/background objects matched visually by DINOv2), hand+affine gating ties uniform temporal coverage within tight statistical noise. The VQ2D lifting came from DINOv2 dense patch matching, densest-gap eviction, `score_z` calibration, and Stage-3 local tracking — *not* from hand/affine gating. Likewise, on **Ego4D-NLQ**, Section 2.2 shows the gain over raw uniform sampling (`+14.76 pp`) comes from OpenCLIP frame embeddings + z-normalized scoring + episode NMS (`Uniform-OpenCLIP-zNMS` reaches `0.3008` vs `SPORE v3` `0.2702`), not from hand gating or `ObjectCapsule` proposals.

### 3.3 Causality Audit (`audit_causality.py`, `n = 18` queries on 8-min clips)

Online prefix ingest (`[0, query_ts]`, fresh causal snapshot per query) matched/exceeded offline capped ingest (`[0, T]`): `Offline thit=0.1111, s@0.25=0.0556, mIoU=0.0512` vs `Causal thit=0.1111, s@0.25=0.1111, mIoU=0.0776` (no future-frame inflation).

### 3.4 Combined 50-Clip Appendix Row (Descriptive Only — Dev Set Included)

Across all 50 VQ2D clips (`18,119.3 s` = `5.033 h`, `302` valid queries, compact store = `920.95 MiB` = `182.98 MiB/hr`; ingest `14,197.6 s` on the 35 held-out clips = `~0.8–1.1×` real-time pre-v3):
- Store-only (`0` MP4 reads, `0.593 s/query`): `tAP@0.25 = 0.0692` (`dev15=0.1221`, `heldout35=0.0554`), `Success = 22.52%`, `SearchEff = 92.60%`.

---

## 4. Amortized Cost, Storage Policy, and Root-Cause Fixes Recorded

1. **Ingest Profiling (`with_mediapipe` vs. `no_mediapipe` vs. Uniform OpenCLIP):** Vectorized GPU preprocessing + FP16 autocast (`embedder.py`), FFmpeg `cap.grab()` skipping (`sources.py`), hysteresis `evict_to` capping (`capsules.py`), and single-pass post-NMS proposal descriptors (`spore_perceiver.py`) cut `nlq_dev6` ingest from `50m 05s` to `27m 55s` (`~1.7–3×` real-time). Profiling clip `11aa6710` (`450 s`, `1,800` frames at 4 fps) isolates the remaining ingest cost: `SporePerceiver` with MediaPipe takes **`205.08 s`** (`1,790` keyframes, `2.19×` rt); disabling MediaPipe (`use_hands=False`) drops it to **`135.74 s`** (`1,453` keyframes, **`1.51×` faster**, saving `33.8%` CPU time); and uniform-FPS decoding + OpenCLIP embedding (`400` frames, no saliency/crop capsules) takes **`19.07 s`** (**`~23.6×` real-time**; `13.4–21.2 s` across all 24 held-out clips).
2. **Measured Storage Breakdown (`150–183 MiB/hr`):**
   - **NLQ (`30` clips, `3.951 h`):** `592.78 MiB` total = **`150.03 MiB/hr`**, split **`125.03 MiB/hr` (`83.3%`, `494.01 MiB`)** `store_evidence/` JPEGs (`640 px` `q=82`) + **`25.00 MiB/hr` (`16.7%`, `98.76 MiB`)** `store.json` index (of which ~74% is base64 FP16 embeddings).
   - **VQ2D (`50` clips, `5.033 h`):** `920.95 MiB` total = **`182.98 MiB/hr`**, split **`156.68 MiB/hr` (`85.6%`, `788.57 MiB`)** `store_evidence/` JPEGs + **`26.30 MiB/hr` (`14.4%`, `132.38 MiB`)** `store.json` index.
   - Re-encoding `store_evidence/` JPEGs at `WebP 640px q=70` cuts frame bytes to **`53.8%`** (`57.9 -> 31.2 KB/frame`); `JPEG 480px q=70` cuts to **`44.7%`** (`25.9 KB/frame`), and production deployments should pair rolling TTL eviction with binary `int8` embedding storage.
3. **Bugs Discovered on `dev15`:** `clip_fps=5.0` vs `.mp4` `30.0` fps; sliding-window `deduped[:48]` truncation + `prefer_latest` tail prior; `add_context` FIFO deletion erasing `t=0..159 s` on 8-min clips (fixed with densest-interior-gap eviction); OpenCLIP `6/12` patch misses fixed with `vit_small_patch14_dinov2.lvd142m` + intra-query `score_z`.
