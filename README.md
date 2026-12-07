

## Results at a glance (140 evaluation briefs)

| | C1 Independent | C3 Shared plan | C3+SR Self-refine | C4 UniGen-Media |
|---|---|---|---|---|
| Supported-claim rate | 0.859 | 0.836 | 0.843 | **0.914** |
| Numeric precision | 0.975 | 0.973 | 0.973 | **1.000** |
| Narration supported by evidence | 0.646 | 0.249 | 0.261 | **0.776** |
| Multimedia consistency index | 0.960 | 0.972 | **0.977** | 0.961 |
| Compute per brief (s) | 11.9 | 19.5 | 30.2 | 31.2 |

Robustness, retrieval-depth, transfer (Granite-3.3-2B; Stable Diffusion v1.5) and post hoc results are in Section 5 of the manuscript; every number is computed from `results/`. Body length: 9,972 words (excluding abstract, tables, captions, equations and references).

## Reproduction (Windows, NVIDIA GPU with >= 8 GB)

1. Double-click `scripts/01_setup.bat` (creates `.venv` inside this folder, installs PyTorch + requirements, runs a GPU smoke test, then starts the worker).
2. The worker executes the JSON jobs in `jobs/queue/` in order. The executed jobs are kept in `jobs/done/` (arguments, start, end, return code) and summarised in `docs/RUN_LOG.md`; copy them back into `jobs/queue/` to re-run everything.
3. Alternatively run modules directly from `code/` with the venv Python, e.g.
   `..\.venv\Scripts\python -m unigen.prepare_data`
   `..\.venv\Scripts\python -m unigen.pipeline --run main --split eval --configs C1,C2,C3,C3SR,C4,A_noret,A_noshared,A_nofact,A_noxmodal,A_norefine,A_nocal`
   `..\.venv\Scripts\python -m unigen.evaluate --run main --kvers`
   `..\.venv\Scripts\python -m unigen.stats --run main`
   `..\.venv\Scripts\python -m unigen.figures --run main`

All caches (`HF_HOME`, `TORCH_HOME`, pip, temp) are redirected into this folder by the worker.
Logic tests without a GPU: set `UNIGEN_FAKE=1` (stub models) and run the same modules.

## Data provenance and licensing

The benchmark is derived from the public `RealTimeData/bbc_news_alltime` dataset (LatestEval, Li et al., AAAI 2024),
monthly snapshots 2025-04 to 2025-06. Article text remains the property of the BBC; `prepare_data.py` re-downloads it,
and `manifest.csv` lists URL, date and section of every article used. Generated illustrations are labelled as
AI-generated and are never presented as photographs. Model licences: Qwen2.5-3B-Instruct (Qwen research licence),
Granite-3.3-2B-Instruct (Apache-2.0), SD-Turbo (Stability AI non-commercial research licence), Stable Diffusion v1.5
(CreativeML OpenRAIL-M), MMS-TTS (CC-BY-NC 4.0); evaluators as listed in the manuscript, Table 4.
