# TechRxiv v1 Preprint + Zenodo Code Release Checklist

> **One canonical DOI rule:** Submit the **paper PDF** to **TechRxiv** only (do **not** simultaneously upload the identical PDF to Zenodo, OSF, ResearchGate, or arXiv). Use **Zenodo** strictly for the **software/code/manifest archive** DOI (linked inside the TechRxiv PDF). Keep Zenodo PDF hosting as a fallback *only* if TechRxiv stalls past ~Dec 30 or rejects scope.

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
1. Push the final commit on `research/spore-perception` to the canonical GitHub repository (`https://github.com/g1gowda123/chronicle` — currently linked in `spore_preprint.tex` and `CITATION.cff`; or confirm if you prefer `https://github.com/g1gowda123/spore-perception`).
2. Link GitHub repo → **Zenodo** (`Settings → GitHub → Enable`), then create a GitHub release tag `v1.0.0-preprint` (MIT License for code).
3. Record the minted software DOI (e.g., `10.5281/zenodo.xxxxxxx`) and paste it into the Reproducibility paragraph of [spore_preprint.tex](spore_preprint.tex), recompile, and upload the PDF to TechRxiv.
4. Confirm the release includes **no** Ego4D video files, **no** restricted model weights (`PE-Core`, `VideoCLIP-XL-v2`), and **no** API keys — only MIT source code, JSON manifests, and figure scripts.

## 3. TechRxiv Upload Checks
- [ ] PDF compiles cleanly with zero broken references (`[?]`) and zero overfull margins.
- [ ] Visually inspected **every rendered page** of `paper/spore_preprint.pdf`.
- [ ] Verified author legal name, affiliation, email, and ORCID in `paper/spore_preprint.tex`.
- [ ] Verified **non-commercial license disclosures** (`PE-Core` Meta gated HF card; `VideoCLIP-XL-v2` `cc-by-nc-sa-4.0`).
- [ ] Verified **subset scope disclosure** (`nlq_heldout24` = 24 clips / 359 Qs, `vq_heldout35` = 35 clips / 209 Qs — NOT full official val, NO SOTA claims).
- [ ] Verified **scoped negative claims** (`V-JEPA 2`, `VideoCLIP-XL-v2`, `Qwen2.5-VL-3B` scoped strictly to tested integration recipes).
- [ ] **No unverified citations** (checked arXiv IDs & author lists via web search; no `HiTeA 20.12%`, no fabricated LTE VQ2D numbers).

## 4. Fallback Plan (Target: Live DOI Before 2027-01-01)
- Submit to **TechRxiv** immediately (usually 2–5 business days moderation; holiday delay possible around Dec 25–31).
- If TechRxiv has **not** published by **2026-12-30** (or declines scope), decide whether to wait 1–2 extra days for TechRxiv's higher IEEE prestige or withdraw cleanly and upload the **same PDF** to **Zenodo** (instant DOI before Jan 1). Never leave the identical PDF live on both simultaneously.

## 5. Planned v2 (arXiv Later, Once Endorsement + `LAB22_API_KEY` Available)
- Run full official `nlq_val` (reconciling v2.0 `4,554` queries vs. `LTE` `5,462`).
- Add **M1** transductive visual-graph ranking/occurrence disambiguation (on branch `method/m1-transductive`) targeting the `Rank-1 (0.2284) -> Any-Hit@32 (0.7382)` gap.
- Add optional deep native `V-JEPA 2` (`V1/V2`) / `VideoCLIP-XL-v2` (`C1/C2/C3`) tests if warranted.
- Submit expanded v2 to **arXiv** citing the TechRxiv v1 DOI.
