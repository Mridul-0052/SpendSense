# SpendSense: Cloud & AI Cost × Performance Recommender

A prototype that ingests **AWS CUR files**, **resource telemetry** (Datadog / OTEL style) and **LLM gateway logs**
(tokens, model, latency, request metadata per application), evaluates every resource and AI workload against
cost, performance and efficiency objectives, and produces a **ranked list of actionable recommendations**.

Each recommendation carries an **estimated monthly saving**, the **expected performance / quality impact**,
a **confidence score**, a **risk score** and a **stated rationale**, and can be **accepted or rejected** by its owner.

## Quick start

```bash
pip install -r requirements.txt
python generate_data.py          # writes data/cur.csv, data/telemetry.csv, data/ai_usage.jsonl
streamlit run app.py             # opens http://localhost:8501
```

Or run the engine on its own: `python engine.py data`

## How it works

```
CUR (.csv) ─┐
Telemetry ──┼─> normalise ─> join on resource_id / app tag ─> rule evaluators ─> score ─> rank ─> review (accept/reject)
AI logs ────┘                                                     │
                                                         unit economics ($ per business outcome)
```

| Area | Rules |
|---|---|
| Infrastructure | Rightsize, change instance family (x86 → Graviton), schedule non-prod, consolidate idle fleets, Savings Plan coverage (sized on the post-optimisation baseline) |
| AI | Model routing by task complexity, prompt caching, semantic/response cache, context reduction, batch inference for async work, retry & agent-loop waste, provisioned vs on-demand throughput |

**Scoring:** `priority = monthly_saving × confidence × (1 − risk)`

* *confidence* = rule base confidence × data coverage (days observed / 30) × usage stability × tag completeness (AI: × sample size)
* *risk* = operational or quality risk of the change type (see `config.py`)
* overlapping recommendations on the same target are stacked multiplicatively for the "realisable savings" headline, so the total is not double counted

## Files

| File | Purpose |
|---|---|
| `config.py` | Prices, thresholds, risk weights. All prices are illustrative; provisioned-throughput prices are placeholders |
| `generate_data.py` | One month of synthetic data with planted inefficiencies and healthy controls |
| `engine.py` | Loading, joining, rules, scoring, ranking, unit economics |
| `app.py` | Streamlit dashboard: KPIs, ranked chart, review queue, spend views, AI unit economics, export |

## Input schemas

* **CUR**: CUR 2.0 snake_case columns (`line_item_resource_id`, `line_item_unblended_cost`, `product_instance_type`,
  `pricing_term`, `resource_tags_user_app/team/env` ...). Legacy `lineItem/UnblendedCost` headers are also accepted.
* **Telemetry**: `timestamp, resource_id, cpu_pct, mem_pct, latency_p95_ms, error_rate_pct, request_count` (hourly).
* **AI logs (JSONL)**: `timestamp, app, team, model, task_type, input_tokens, system_prompt_tokens, context_tokens,
  output_tokens, cached_input_tokens, latency_ms, status, retry_of, trace_id, step, prompt_hash, latency_sla, outcome, sample_rate`.

## Limitations / next steps

* Synthetic data and list prices. Next: read CUR from S3 via Athena, pull metrics from the Datadog / CloudWatch APIs, and read the Bedrock invocation logs.
* Task complexity uses the `task_type` label plus token-length heuristics. Next: a small classifier, then validate routing on an offline eval set before rollout.
* Accept/reject is held in the session. Next: persist decisions and use them to tune thresholds and confidence for each team.
