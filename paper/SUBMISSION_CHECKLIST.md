# v1 Preprint (Zenodo) + Code Release Checklist

> **One canonical DOI rule:** **Preprint v1** is published on **Zenodo** (`https://doi.org/10.5281/zenodo.25632068`, `CC BY 4.0`) because TechRxiv submissions were closed during its platform transition (last posted 2026-03-06). **Software/code/manifests** are archived separately on **Zenodo** (`https://doi.org/10.5281/zenodo.25631726`, MIT, release `v1.0.0-preprint`). Do **not** upload the identical v1 PDF to another preprint server; reserve **arXiv** for expanded v2.

## 1. Pre-Upload Metadata (Check & Replace Placeholders!)
- **Author Name(s):** **Done** (`Jeevan Gowda GM` + ORCID `0009-0007-4341-8270` in [spore_preprint.tex](spore_preprint.tex) and [../CITATION.cff](../CITATION.cff)).
- **Affiliation:** **Done** (`Department of Computer Science and Engineering, Dayananda Sagar College of Engineering, Bangalore, India`).
- **Email:** Verify `jeevangowdagm101@gmail.com` or swap to institutional email if preferred.
- **Title:** `SPORE: An Empirical Systems Study of Training-Free Egocentric Video Indexing`
- **Primary Category (TechRxiv):** `Computing and Processing` → `Computer Vision and Pattern Recognition` (secondary: `Artificial Intelligence` / `Multimedia Systems`).
- **Preprint Type:** Original research / Empirical systems & diagnostic study.
- **License (Paper PDF):** `CC BY 4.0` (standard open preprint license — compatible with later arXiv v2 submission and peer-reviewed venues; check any venue policy if you plan a specific conference later).
- **Keywords:** `egocentric video`, `episodic memory`, `temporal grounding`, `Ego4D`, `edge inference`, `open-vocabulary retrieval`, `negative results`.
- **Conflict of Interest / Funding:** Declare none (or update as appropriate).
- **AI Assistance Disclosure:** TechRxiv/IEEE policies ask authors to disclose generative AI assistance used for editing/drafting/coding if applicable — review TechRxiv's current submission form wording carefully and answer accurately.

## 2. Zenodo Software / Artifact Release (Separate DOI — Do FIRST so PDF can cite it if desired)
1. **Done** — Pushed `research/spore-perception` (`33c52b8`) to the canonical GitHub repository (`https://github.com/g1gowda123/chronicle`).
2. **Done** — Linked `g1gowda123/chronicle` → **Zenodo**, published release tag `v1.0.0-preprint` (MIT License for code).
3. **Done** — Minted software DOI: `10.5281/zenodo.25631726` (`https://doi.org/10.5281/zenodo.25631726`), added to the Reproducibility paragraph of [spore_preprint.tex](spore_preprint.tex) and recompiled [spore_preprint.pdf](spore_preprint.pdf).
4. Confirm the release includes **no** Ego4D video files, **no** restricted model weights (`PE-Core`, `VideoCLIP-XL-v2`), and **no** API keys — only MIT source code, JSON manifests, and figure scripts.

## 3. Preprint v1 Publication Checks (Completed 2026-12-25)
- [x] **Preprint v1 live on Zenodo:** `https://doi.org/10.5281/zenodo.25632068` (`Publication / Preprint`, `CC BY 4.0`, `is supplemented by 10.5281/zenodo.25631726`).
- [x] PDF compiles cleanly (`7` pages, zero `Overfull \hbox`, zero broken references).
- [x] Visually inspected rendered pages and figures of `paper/spore_preprint.pdf`.
- [x] Verified author legal name, affiliation, email, and ORCID (`0009-0007-4341-8270`) in `paper/spore_preprint.tex`.
- [x] Verified **non-commercial license disclosures** (`PE-Core` Meta gated HF card; `VideoCLIP-XL-v2` `cc-by-nc-sa-4.0`; `Qwen2.5-VL-3B` Qwen Research License; `YOLO-World` upstream license).
- [x] Verified **subset scope disclosure** (`nlq_heldout24` = 24 clips / 359 Qs, `vq_heldout35` = 35 clips / 209 Qs — NOT full official val, NO SOTA claims).
- [x] Verified **scoped negative claims** (`V-JEPA 2`, `VideoCLIP-XL-v2`, `Qwen2.5-VL-3B` scoped strictly to tested integration recipes).
- [x] **No unverified citations** (checked arXiv IDs & author lists via web search; no `HiTeA 20.12%`, no fabricated LTE VQ2D numbers).

## 4. Post-Publish Follow-Ups
- Add `10.5281/zenodo.25632068` and `10.5281/zenodo.25631726` to ORCID Works (`https://orcid.org/0009-0007-4341-8270`).
- Use the live Zenodo preprint + code DOIs as proof-of-work when requesting a `cs.CV` arXiv endorsement (DSCE faculty/alumni or cited first authors).

## 5. Planned v2 (arXiv Later, Once Endorsement + `LAB22_API_KEY` Available)
- Run full official `nlq_val` (reconciling v2.0 `4,554` queries vs. `LTE` `5,462`).
- Add **M1** transductive visual-graph ranking/occurrence disambiguation (on branch `method/m1-transductive`) targeting the `Rank-1 (0.2284) -> Any-Hit@32 (0.7382)` gap.
- Add optional deep native `V-JEPA 2` (`V1/V2`) / `VideoCLIP-XL-v2` (`C1/C2/C3`) tests if warranted.
- Submit expanded v2 to **arXiv** citing the Zenodo v1 DOI (`10.5281/zenodo.25632068`).
