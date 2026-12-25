# 5-minute demo recording script

Before you record: run `streamlit run app.py`, set the browser zoom to about 90%, close other tabs, and do one practice run.
Use OBS, the Windows Game Bar (Win + Alt + R) or Loom.

---

**0:00–0:30 · Problem**
> "XYZ's engineering and finance teams run on AWS. Cost lives in CUR files, performance lives in Datadog or OTEL, and AI usage
> lives in gateway logs. Nothing connects them, so infrastructure is rightsized by hand and AI apps run on the most expensive model.
> I built SpendSense to join these three sources and turn them into ranked, explainable recommendations."

**0:30–1:15 · Architecture** (show the README diagram or the 1-page doc)
> "There are three inputs: CUR, hourly telemetry and per-request LLM logs. I join infrastructure on resource ID and AI on app tags,
> and I reconcile log-derived AI cost against the Bedrock lines in CUR. Twelve rules evaluate every resource and workload.
> Each recommendation gets priority = saving × confidence × (1 − risk)."

**1:15–1:45 · Header KPIs**
> "This is one month: $45k of spend, and 71% of it is AI. That's the gap the brief talks about. The engine finds about $20.8k a month
> of realisable savings. Overlapping recommendations are stacked, not added, so the number isn't inflated."

**1:45–3:15 · Recommendations** (open three or four expanders)
- **REC-001 Prompt caching on support-bot.** "Every call resends a 1,400-token system prompt to Opus. Caching bills it at 10%. There's no quality risk, so confidence is 0.85."
- **REC-002 Model routing.** "FAQ answers are short, simple tasks running on Opus. Haiku costs about 95% less and is about 4x faster. The impact is marked Medium, so the guard-rail is an eval set with at least 98% agreement and Opus as the fallback."
- **REC-005 Rightsize the checkout fleet.** "Twenty m5.2xlarge instances with a p95 CPU of 17%. One size down projects to about 35%, still under the 70% target."
- **Retry / loop waste.** "13% of the code-review agent's traces loop past 8 steps, and throttled calls are retried as duplicates. That's 32% of the app's spend."
- Point out the **Commitment** item: "The Savings Plan is sized on the baseline that remains after rightsizing, so it's never over-committed."
- Point out **REC-015 (untagged)**: "No owner tags, so confidence drops and the rationale asks to confirm the owner."

**3:15–3:45 · Accept / reject**
> Accept REC-001, reject REC-003 ("we'd want an AWS quote first"). Show "Accepted so far" update, filter by Team = cx, then the Decisions tab and download the JSON.

**3:45–4:15 · Spend overview + AI unit economics**
> "Cost per business outcome: the support bot costs about 12 cents per resolved ticket, and the code-review agent about 16 cents per PR.
> The logs reconcile to 100% of the Bedrock spend in CUR."

**4:15–5:00 · Limits & next steps**
> "The data is synthetic and the prices are illustrative, but the schemas follow real CUR 2.0 and gateway-log fields, so connecting
> Athena, Datadog and Bedrock invocation logs replaces only the loaders. Next steps are a learned task-complexity classifier,
> LLM-as-judge quality gates before routing, and feeding accept/reject decisions back into confidence. Thank you."
