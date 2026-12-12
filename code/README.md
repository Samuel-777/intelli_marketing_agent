# Marketing campaign agent

## Run

From the repository root:

```text
python3 code/main.py
```

The command reads `dataset/marketing_requests.csv`, applies the historical cutoff for each request, writes `output.csv`, and generates evaluator reports and scored traces under `code/evaluation/`.

## Architecture

- `tools.py` provides parameterized SQLite and campaign-brief retrieval.
- `models.py` defines a normalized candidate record.
- `agent.py` joins eligible scopes, deliveries, outcomes, and secondary reports; calculates cost, confirmed count, or net value; applies budget and ad/scope limits; and emits the required JSON structures.
- `evaluator.py` performs independent schema, budget, evidence, and eligible-scope checks.
- `main.py` is the reproducible entry point and CSV writer.

The full run is deterministic and uses no external model API, so model usage and cost are zero.
