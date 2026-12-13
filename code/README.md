# Marketing campaign agent

## Setup and run

Run these commands from the repository root. The optional LLM and vision features
remain disabled unless configured; the local deterministic pipeline can generate
the output without API credentials.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r code/requirements.txt
python code/main.py
```

macOS/Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt
python3 code/main.py
```

The entry point reads `dataset/marketing_requests.csv` and the supplied SQLite
evidence, applies each request's `as_of` cutoff, and atomically writes the
official-schema `output.csv` at the repository root. It also writes one
evaluator verdict per case to `code/evaluation/evaluation.md`, observed API
usage to `code/evaluation/usage_report.md`, and agent traces to
`code/evaluation/scored_traces/`.

## Architecture and evidence

- `tools.py` retrieves eligible records from SQLite, selecting the latest
  applicable outcome, secondary-metric, and ad-limit reports at the cutoff.
- `request_interpreter.py` validates structured fields and only extracts
  constraints stated explicitly in the request; an optional configured LLM may
  assist with interpretation.
- `metrics.py` calculates evidence-backed KPIs, while `comparison_analyzer.py`
  distinguishes completed, pending, inconclusive, and invalid comparisons. It
  reports a two-sided Fisher exact test and a Newcombe-Wilson interval; neither
  is treated as a winner when the evidence is insufficient.
- `budget_optimizer.py` enforces total, scope, ad, and minimum-block constraints
  with decimal monetary arithmetic. Spending is not forced merely to use the
  full budget.
- `media_analyzer.py` reads local image/video assets and samples at most three
  representative frames per video. Metadata and extracted frames are not
  represented as semantic findings; vision analysis is optional.
- `evaluator.py` independently checks output shape, case coverage, budget
  reconciliation, evidence references, and eligible scopes.

With LLM/vision disabled, recommendations and allocations are deterministic
and no external model is called. The usage report records zero model calls and
tokens; no API cost is claimed. Enabling external APIs may add model-dependent
interpretation or observations, while Python retains control of evidence
retrieval, calculations, and hard budget constraints.
