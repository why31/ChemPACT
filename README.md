# ChemPACT

Code accompanying the ChemPACT benchmark for evaluating chemical correctness
and adherence to task instructions.

## Repository layout

- `scripts/pipeline/`: task generation, auditing, grading-schema construction,
  judging, and CoreCC patching.
- `scripts/query/`: OpenAI-compatible API and local-model query runners.
- `scripts/analysis/`: result-analysis utilities.
- `scripts/plotting/`: scripts used to generate manuscript figures.
- `scripts/steering/`: activation-steering experiment runner.
- `data/benchmark/`: the 900-item ChemPACT benchmark definition (225 task families, four levels each).
- `data/workflows/`: public environment data referenced by interactive L3 tasks.
- `data/analysis_tables/`: structured tables underlying the reported analyses.

The benchmark contains the 157-family ChemPACT-Core set (628 tasks) and a
68-family extension (272 tasks). Fourteen L3 tasks include an interactive
workflow specification and reference environment data in `data/workflows/`.
The analysis tables in this repository report results on ChemPACT-Core unless
their accompanying table identifies another sample explicitly.

## Setup

Python 3.10 or newer is recommended. Install the packages used by the script
you plan to run, including `openai`, `httpx`, `numpy`, `pandas`, `torch`,
`transformers`, and (for chemistry utilities) `rdkit` and `pubchempy`.

API-based scripts read configuration from environment variables:

```powershell
$env:CHEMPACT_API_KEY = "your-api-key"
$env:CHEMPACT_API_BASE_URL = "https://api.openai.com/v1"
```

See `.env.example` for the variable names. Never commit credentials or model
outputs. Input and output paths are configured at the top of each script (or,
for the query runners, through environment variables where documented).

## License

This repository is released under the Apache License 2.0. See `LICENSE`.
