"""
Generates one month of synthetic but realistic input data:

  data/cur.csv          AWS Cost & Usage Report (CUR 2.0 style columns, daily line items)
  data/telemetry.csv    Hourly utilisation / latency / errors per resource (Datadog/OTEL-like export)
  data/ai_usage.jsonl   LLM gateway logs: one row per logged request (with sample_rate)

The data contains deliberately planted inefficiencies (over-provisioned prod fleet,
always-on dev boxes, idle internal-tools servers, premium model used for simple
tasks, repeated FAQ prompts, bloated context, a looping agent ...) plus healthy
resources, so the engine can be checked for both hits and false positives.

Usage:  python generate_data.py [--out data] [--seed 42]
"""
import argparse
import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import INSTANCE_PRICES, MODELS

START = datetime(2026, 11, 1)
DAYS = 30
HOURS = DAYS * 24

# ---------------------------------------------------------------------------
# Infrastructure inventory
# profile: "steady" (24/7 with daily curve), "office" (busy weekdays 9-20, idle otherwise)
# ---------------------------------------------------------------------------
FLEET = [
    # id prefix, count, service, type, app, team, env, cpu_mean, mem_mean, profile, arm_ready, tagged
    ("i-0a1checkout", 20, "AmazonEC2", "m5.2xlarge", "checkout-api", "payments", "prod", 14, 26, "steady", False, True),
    ("i-0b2search", 10, "AmazonEC2", "m5.xlarge", "search-service", "platform", "prod", 46, 55, "steady", True, True),
    ("i-0c3orders", 8, "AmazonEC2", "c5.2xlarge", "orders-api", "payments", "prod", 58, 62, "steady", False, True),
    ("i-0d4tools", 4, "AmazonEC2", "t3.large", "internal-tools", "it", "prod", 3.5, 14, "steady", False, True),
    ("i-0e5legacy", 1, "AmazonEC2", "m5.xlarge", None, None, None, 9, 20, "steady", False, False),
    ("i-0f6dev", 8, "AmazonEC2", "m5.xlarge", "checkout-api-dev", "payments", "dev", 22, 35, "office", False, True),
    ("db-orders-prod", 1, "AmazonRDS", "db.r5.xlarge", "orders-api", "payments", "prod", 42, 68, "steady", False, True),
    ("db-analytics-stg", 1, "AmazonRDS", "db.r5.xlarge", "analytics", "data", "staging", 30, 50, "office", False, True),
]
# orders-api fleet is already covered by a Savings Plan
SP_COVERED_APPS = {"orders-api"}


def _hour_index():
    return pd.date_range(START, periods=HOURS, freq="h")


def gen_infra(rng):
    ts = _hour_index()
    hour = ts.hour.values
    dow = ts.dayofweek.values
    diurnal = 0.65 + 0.55 * np.clip(np.sin((hour - 6) / 24 * 2 * np.pi), -0.3, 1)  # peak mid-day
    office = ((dow < 5) & (hour >= 9) & (hour < 20)).astype(float)

    tele_frames, cur_rows, inventory = [], [], []
    for prefix, count, svc, itype, app, team, env, cpu_m, mem_m, profile, arm, tagged in FLEET:
        for k in range(count):
            rid = f"{prefix}{k + 1:02d}" if count > 1 else prefix
            if profile == "steady":
                load = diurnal
            else:
                load = office * 1.6 + 0.04
            noise = rng.normal(1, 0.08, HOURS)
            cpu = np.clip(cpu_m * load * noise, 0.3, 100)
            mem = np.clip(mem_m * (0.85 + 0.15 * load) * rng.normal(1, 0.03, HOURS), 2, 100)
            if profile == "office":
                mem = np.where(office > 0, mem, mem * 0.6)
            reqs = (rng.poisson(lam=np.maximum(load, 0.01) * 900)).astype(int) if env == "prod" else (load * 40).astype(int)
            lat = np.clip(40 + 1.2 * cpu + rng.normal(0, 6, HOURS), 15, None)
            err = np.clip(rng.normal(0.2, 0.08, HOURS) + (cpu > 85) * 1.5, 0, None)
            tele_frames.append(pd.DataFrame({
                "timestamp": ts, "resource_id": rid, "cpu_pct": cpu.round(2), "mem_pct": mem.round(2),
                "latency_p95_ms": lat.round(1), "error_rate_pct": err.round(3), "request_count": reqs,
            }))
            inventory.append(rid)
            price = INSTANCE_PRICES[itype]
            covered = app in SP_COVERED_APPS
            for d in range(DAYS):
                day = START + timedelta(days=d)
                cur_rows.append({
                    "bill_billing_period_start_date": START.date().isoformat(),
                    "line_item_usage_start_date": day.isoformat(),
                    "line_item_usage_end_date": (day + timedelta(days=1)).isoformat(),
                    "line_item_line_item_type": "SavingsPlanCoveredUsage" if covered else "Usage",
                    "line_item_product_code": svc,
                    "line_item_usage_type": f"USE1-BoxUsage:{itype}" if svc == "AmazonEC2" else f"USE1-InstanceUsage:{itype}",
                    "line_item_resource_id": rid,
                    "product_instance_type": itype,
                    "product_region_code": "us-east-1",
                    "pricing_term": "SavingsPlan" if covered else "OnDemand",
                    "line_item_usage_amount": 24.0,
                    "line_item_unblended_cost": round(24 * price, 4),
                    "savings_plan_savings_plan_effective_cost": round(24 * price * 0.73, 4) if covered else 0.0,
                    "resource_tags_user_app": app or "",
                    "resource_tags_user_team": team or "",
                    "resource_tags_user_env": env or "",
                    "resource_tags_user_arm_ready": "true" if arm else "",
                })
    # some spend the engine does not evaluate (storage / transfer) for realism
    for d in range(DAYS):
        day = START + timedelta(days=d)
        for svc, ut, cost, app in [("AmazonS3", "USE1-TimedStorage-ByteHrs", 41.0, "data-lake"),
                                    ("AWSDataTransfer", "USE1-DataTransfer-Out-Bytes", 23.5, "")]:
            cur_rows.append({
                "bill_billing_period_start_date": START.date().isoformat(),
                "line_item_usage_start_date": day.isoformat(),
                "line_item_usage_end_date": (day + timedelta(days=1)).isoformat(),
                "line_item_line_item_type": "Usage", "line_item_product_code": svc,
                "line_item_usage_type": ut, "line_item_resource_id": "", "product_instance_type": "",
                "product_region_code": "us-east-1", "pricing_term": "OnDemand",
                "line_item_usage_amount": 0.0, "line_item_unblended_cost": round(cost * rng.uniform(0.9, 1.1), 4),
                "savings_plan_savings_plan_effective_cost": 0.0,
                "resource_tags_user_app": app, "resource_tags_user_team": "data" if app else "",
                "resource_tags_user_env": "prod" if app else "", "resource_tags_user_arm_ready": "",
            })
    return pd.concat(tele_frames, ignore_index=True), cur_rows


# ---------------------------------------------------------------------------
# AI gateway logs
# ---------------------------------------------------------------------------
def _h(text):
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def _rand_ts(rng, office_bias=True):
    d = int(rng.integers(0, DAYS))
    if office_bias:
        h = int(np.clip(rng.normal(14, 4), 0, 23))
    else:
        h = int(rng.integers(0, 24))
    return START + timedelta(days=d, hours=h, minutes=int(rng.integers(0, 60)), seconds=int(rng.integers(0, 60)))


def _cost(model, tin, tout):
    p = MODELS[model]
    return (tin * p["in"] + tout * p["out"]) / 1e6


def _latency(rng, model, tout, tin):
    base = 350 + tin * 0.02 + tout * 12
    return int(base * MODELS[model]["latency"] * rng.lognormal(0, 0.2))


def gen_ai(rng):
    rows = []

    def add(**r):
        r.setdefault("request_id", str(uuid.UUID(int=int(rng.integers(0, 2**63)) << 64 | int(rng.integers(0, 2**63)))))
        r.setdefault("cached_input_tokens", 0)
        r["input_tokens"] = r["system_prompt_tokens"] + r["context_tokens"] + r["user_tokens"]
        billed = r["status"] != "throttled"   # throttled (429) calls are not billed
        r["cost_usd"] = round(_cost(r["model"], r["input_tokens"], r["output_tokens"]), 6) if billed else 0.0
        r["timestamp"] = r["timestamp"].isoformat()
        rows.append(r)

    # 1) support-bot: premium model for everything, big shared system prompt, repeated FAQs
    faq_pool = [f"faq question {i}" for i in range(60)]
    for _ in range(15000):
        t = rng.choice(["intent_classification", "faq_answer", "complex_troubleshooting"], p=[0.45, 0.35, 0.20])
        if t == "intent_classification":
            user, ctx, out, prompt = int(rng.integers(40, 250)), 0, int(rng.integers(5, 25)), f"msg{rng.integers(0, 10**9)}"
        elif t == "faq_answer":
            q = faq_pool[min(int(rng.zipf(1.6)) - 1, 59)] if rng.random() < 0.7 else f"rare{rng.integers(0, 10**9)}"
            user, ctx, out, prompt = int(rng.integers(30, 120)), 450, int(rng.integers(120, 260)), q
        else:
            user, ctx, out, prompt = int(rng.integers(300, 900)), 2400, int(rng.integers(400, 800)), f"case{rng.integers(0, 10**9)}"
        ok = rng.random() > 0.01
        add(timestamp=_rand_ts(rng), app="support-bot", team="cx", model="claude-opus-4", task_type=t,
            system_prompt_tokens=1400, context_tokens=ctx, user_tokens=user, output_tokens=out,
            latency_ms=_latency(rng, "claude-opus-4", out, 1400 + ctx + user), status="success" if ok else "error",
            retry_of=None, trace_id=None, step=1, prompt_hash=_h("support|" + prompt), latency_sla="realtime",
            outcome=("resolved" if rng.random() < 0.72 else "escalated") if t != "intent_classification" else None,
            sample_rate=20)

    # 2) doc-summarizer: nightly job, huge retrieved context, sent synchronously
    for _ in range(2000):
        ctx = int(rng.normal(44000, 6000))
        out = int(rng.integers(600, 1000))
        add(timestamp=_rand_ts(rng, office_bias=False).replace(hour=int(rng.integers(0, 4))),
            app="doc-summarizer", team="legal-ops", model="claude-sonnet-4", task_type="summarization",
            system_prompt_tokens=600, context_tokens=ctx, user_tokens=60, output_tokens=out,
            latency_ms=_latency(rng, "claude-sonnet-4", out, ctx), status="success", retry_of=None,
            trace_id=None, step=1, prompt_hash=_h(f"doc{rng.integers(0, 10**9)}"), latency_sla="async",
            outcome="summary_delivered", sample_rate=5)

    # 3) code-review-agent: multi-step agent; ~15% of traces loop; throttling retries
    for tr in range(1500):
        trace = f"trace-{tr:05d}"
        looping = rng.random() < 0.15
        steps = int(rng.integers(12, 26)) if looping else int(rng.integers(2, 6))
        t0 = _rand_ts(rng)
        for s in range(1, steps + 1):
            same = looping and s > 4
            prompt = f"{trace}|tool_call|{'stuck' if same else s}"
            tin_ctx = int(rng.integers(4000, 7000))
            out = int(rng.integers(300, 700))
            ts = t0 + timedelta(seconds=20 * s)
            status = "throttled" if rng.random() < 0.07 else "success"
            add(timestamp=ts, app="code-review-agent", team="eng-productivity", model="claude-sonnet-4",
                task_type="code_review", system_prompt_tokens=900, context_tokens=tin_ctx, user_tokens=200,
                output_tokens=out if status == "success" else 0,
                latency_ms=_latency(rng, "claude-sonnet-4", out, tin_ctx), status=status, retry_of=None,
                trace_id=trace, step=s, prompt_hash=_h(prompt), latency_sla="realtime",
                outcome=("pr_reviewed" if s == steps else None), sample_rate=8)
            if status == "throttled":  # client retries immediately (up to 3x)
                parent = rows[-1]["request_id"]
                for _r in range(int(rng.integers(1, 4))):
                    add(timestamp=ts + timedelta(seconds=1), app="code-review-agent", team="eng-productivity",
                        model="claude-sonnet-4", task_type="code_review", system_prompt_tokens=900,
                        context_tokens=tin_ctx, user_tokens=200, output_tokens=out,
                        latency_ms=_latency(rng, "claude-sonnet-4", out, tin_ctx), status="success",
                        retry_of=parent, trace_id=trace, step=s, prompt_hash=_h(prompt), latency_sla="realtime",
                        outcome=None, sample_rate=8)

    # 4) search-rerank: steady, flat, very high volume (global traffic), latency critical
    for _ in range(10000):
        ts = _rand_ts(rng, office_bias=False)
        add(timestamp=ts, app="search-rerank", team="platform", model="claude-sonnet-4", task_type="rerank",
            system_prompt_tokens=300, context_tokens=int(rng.integers(450, 750)), user_tokens=40,
            output_tokens=int(rng.integers(25, 55)), latency_ms=_latency(rng, "claude-sonnet-4", 40, 900),
            status="success", retry_of=None, trace_id=None, step=1, prompt_hash=_h(f"q{rng.integers(0, 10**9)}"),
            latency_sla="realtime", outcome="results_served", sample_rate=400)
    return rows


def bedrock_cur_rows(ai_df):
    """Bedrock spend as it shows up in CUR: daily totals per app/model, input and output tokens."""
    df = ai_df[ai_df["status"] != "throttled"].copy()
    df["day"] = pd.to_datetime(df["timestamp"]).dt.floor("D")
    df["in_w"] = df["input_tokens"] * df["sample_rate"]
    df["out_w"] = df["output_tokens"] * df["sample_rate"]
    rows = []
    for (day, app, team, model), g in df.groupby(["day", "app", "team", "model"]):
        p = MODELS[model]
        for kind, tok, price in [("input", g["in_w"].sum(), p["in"]), ("output", g["out_w"].sum(), p["out"])]:
            rows.append({
                "bill_billing_period_start_date": START.date().isoformat(),
                "line_item_usage_start_date": day.isoformat(),
                "line_item_usage_end_date": (day + timedelta(days=1)).isoformat(),
                "line_item_line_item_type": "Usage", "line_item_product_code": "AmazonBedrock",
                "line_item_usage_type": f"USE1-{model}-{kind}-tokens",
                "line_item_resource_id": f"arn:aws:bedrock:us-east-1::foundation-model/{model}",
                "product_instance_type": "", "product_region_code": "us-east-1", "pricing_term": "OnDemand",
                "line_item_usage_amount": float(tok), "line_item_unblended_cost": round(tok * price / 1e6, 4),
                "savings_plan_savings_plan_effective_cost": 0.0,
                "resource_tags_user_app": app, "resource_tags_user_team": team,
                "resource_tags_user_env": "prod", "resource_tags_user_arm_ready": "",
            })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)

    tele, cur_rows = gen_infra(rng)
    ai_rows = gen_ai(rng)
    ai_df = pd.DataFrame(ai_rows)
    cur = pd.DataFrame(cur_rows + bedrock_cur_rows(ai_df))

    tele.to_csv(os.path.join(a.out, "telemetry.csv"), index=False)
    cur.to_csv(os.path.join(a.out, "cur.csv"), index=False)
    with open(os.path.join(a.out, "ai_usage.jsonl"), "w") as f:
        for r in ai_rows:
            f.write(json.dumps(r) + "\n")
    print(f"CUR rows: {len(cur):,}  telemetry rows: {len(tele):,}  AI log rows: {len(ai_rows):,}")
    print(f"Total CUR cost: ${cur['line_item_unblended_cost'].sum():,.0f}")


if __name__ == "__main__":
    main()
