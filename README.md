# OrthoCheck

**Open-Source 3D Craniofacial Verification Platform, ORTHO-ACC Reporting Checklist, and Reproducible Dataset for Digital Orthognathic Skeletal Accuracy Studies**

## Overview

OrthoCheck accompanies the study *"Reporting Deficits, LLM Misendorsement of 2 mm Claims, and the ORTHO-ACC/OrthoCheck Framework in Digital Orthognathic Surgery"*. It provides a browser-based, zero-backend interactive verification platform alongside the aggregate audit dataset (N = 152 clinical studies), Monte Carlo simulation suite (20 scenarios, 400,000 3D displacement vectors, fixed seed `20261226`), and dual-clinician blinded inter-rater scoring data (n = 75).

## Interactive Web Platform (`index.html`)

The standalone platform integrates four operational modules:
1. **2 mm Claim & Paired RMSD Auditor**: Deterministic rule engine auditing 2 mm clinical accuracy claims and verifying the paired RMSD mathematical identity across axial and 3D summary metrics.
2. **Coupled 3D Skull & Monte Carlo Simulator**: Interactive WebGL full human skull coordinate visualizer (9 orthognathic landmarks: ANS, PNS, A, U1, B, Pog, Me, GoL, GoR) coupled with a 3D Euclidean sphere vs. axial threshold Monte Carlo simulator.
3. **ORTHO-ACC Interactive Checklist**: 10-item minimum reporting checklist with live scoring and structured table export.
4. **Empirical Evidence & LLM Benchmark Explorer**: Interactive summary of the 152-study meta-research audit and four-model paired LLM evaluation (GPT, Gemini, DeepSeek, Qwen across Baseline, Checklist Prompt, and OrthoCheck Guardrail conditions).

## Repository Contents

- `index.html` — Self-contained OrthoCheck interactive 3D web platform (deployable directly via GitHub Pages).
- `data/included_152_studies_audit.csv` — Study-level ORTHO-ACC audit and 2 mm claim adjudication dataset (N = 152).
- `data/monte_carlo_20_scenarios.csv` — 20-scenario Monte Carlo simulation outputs (20,000 vectors/scenario).
- `data/human_dual_blind_ratings_75.csv` — Pre-adjudication dual-specialist blinded ratings (n = 75).
- `data/summary_statistics.json` — Aggregate statistical outputs.
- `scripts/mc_full_sap.py` — Reproducible Monte Carlo simulation script (`seed = 20261226`).
- `LICENSE` — MIT License.

## License & Ethics

Released under the MIT License. All datasets contain only aggregate published literature metrics, synthetic simulations, and anonymized model/audit outputs; no identifiable patient data are included.
