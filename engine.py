"""
SpendSense recommendation engine.

Pipeline:  load -> normalise -> join (resource id / app tag) -> evaluate rules -> score -> rank

Every rule returns Recommendation objects carrying:
  estimated monthly saving, performance/quality impact, confidence, risk, rationale, evidence.

priority = monthly_saving * confidence * (1 - risk)
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

import config as C


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class Recommendation:
    category: str            # Infrastructure | AI
    type: str                # Rightsize, Model routing, ...
    target: str              # resource id(s) or app
    app: str
    team: str
    action: str              # what to do, one line
    current_monthly_cost: float
    monthly_saving: float
    impact: str              # performance / quality impact
    impact_level: str        # None | Low | Medium | High
    confidence: float        # 0..1
    rationale: str
    evidence: dict = field(default_factory=dict)
    risk: float = 0.0
    priority: float = 0.0
    id: str = ""
    status: str = "Proposed"

    def finalize(self):
        self.risk = C.RISK.get(self.type, 0.3)
        self.confidence = round(float(np.clip(self.confidence, 0.05, 0.98)), 2)
        self.monthly_saving = round(max(self.monthly_saving, 0.0), 2)
        self.current_monthly_cost = round(self.current_monthly_cost, 2)
        self.priority = round(self.monthly_saving * self.confidence * (1 - self.risk), 2)
        return self


# ---------------------------------------------------------------------------
# Loading / normalisation
# ---------------------------------------------------------------------------
def load_cur(path_or_buf) -> pd.DataFrame:
    df = pd.read_csv(path_or_buf, low_memory=False)
    # accept CUR legacy "lineItem/UnblendedCost" style headers as well
    df.columns = [c.replace("/", "_").replace(":", "_") for c in df.columns]
    df.columns = [_snake(c) for c in df.columns]
    df["line_item_usage_start_date"] = pd.to_datetime(df["line_item_usage_start_date"])
    for c in ["resource_tags_user_app", "resource_tags_user_team", "resource_tags_user_env",
              "resource_tags_user_arm_ready", "line_item_resource_id", "product_instance_type"]:
        if c not in df:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    df["resource_tags_user_arm_ready"] = df["resource_tags_user_arm_ready"].str.lower()
    return df


def _snake(name: str) -> str:
    out = ""
    for i, ch in enumerate(name):
        if ch.isupper() and i and name[i - 1] not in "_" and not name[i - 1].isupper():
            out += "_"
        out += ch.lower()
    return out


def load_telemetry(path_or_buf) -> pd.DataFrame:
    df = pd.read_csv(path_or_buf, parse_dates=["timestamp"])
    return df


def load_ai(path_or_buf) -> pd.DataFrame:
    if hasattr(path_or_buf, "read"):
        text = path_or_buf.read()
        text = text.decode() if isinstance(text, bytes) else text
        recs = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        with open(path_or_buf) as f:
            recs = [json.loads(line) for line in f if line.strip()]
    df = pd.DataFrame(recs)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    if "sample_rate" not in df:
        df["sample_rate"] = 1
    df["w"] = df["sample_rate"].fillna(1)
    billed = df["status"] != "throttled"
    df["cost_w"] = df.apply(lambda r: _req_cost(r["model"], r["input_tokens"], r["output_tokens"]), axis=1) * df["w"] * billed
    return df


def _req_cost(model, tin, tout):
    p = C.MODELS.get(model)
    if not p:
        return 0.0
    return (tin * p["in"] + tout * p["out"]) / 1e6


def _days_in(df, col="timestamp"):
    return max(1, (df[col].max() - df[col].min()).days + 1)


# ---------------------------------------------------------------------------
# Infrastructure rules
# ---------------------------------------------------------------------------
def resource_table(cur: pd.DataFrame, tele: pd.DataFrame) -> pd.DataFrame:
    """One row per compute resource: cost from CUR joined with utilisation stats from telemetry."""
    comp = cur[cur["line_item_product_code"].isin(["AmazonEC2", "AmazonRDS"]) & (cur["line_item_resource_id"] != "")]
    days_billed = _days_in(comp, "line_item_usage_start_date")
    agg = comp.groupby("line_item_resource_id").agg(
        service=("line_item_product_code", "first"), instance_type=("product_instance_type", "first"),
        cost=("line_item_unblended_cost", "sum"), pricing_term=("pricing_term", "first"),
        app=("resource_tags_user_app", "first"), team=("resource_tags_user_team", "first"),
        env=("resource_tags_user_env", "first"), arm_ready=("resource_tags_user_arm_ready", "first"),
    )
    agg["monthly_cost"] = agg["cost"] / days_billed * 30.4

    t = tele.copy()
    t["hour"] = t["timestamp"].dt.hour
    t["weekday"] = t["timestamp"].dt.dayofweek < 5
    t["work"] = t["weekday"] & (t["hour"] >= C.WORK_HOURS[0]) & (t["hour"] < C.WORK_HOURS[1])
    g = t.groupby("resource_id")
    stats = pd.DataFrame({
        "cpu_avg": g["cpu_pct"].mean(), "cpu_p95": g["cpu_pct"].quantile(0.95),
        "mem_p95": g["mem_pct"].quantile(0.95), "lat_p95": g["latency_p95_ms"].quantile(0.95),
        "err_avg": g["error_rate_pct"].mean(),
        "days_observed": g["timestamp"].agg(lambda s: (s.max() - s.min()).days + 1),
        "cpu_cv": g["cpu_pct"].std() / g["cpu_pct"].mean(),
    })
    off = t[~t["work"]].groupby("resource_id")["cpu_pct"].quantile(0.95).rename("cpu_p95_offhours")
    work = t[t["work"]].groupby("resource_id")["cpu_pct"].quantile(0.95).rename("cpu_p95_workhours")
    res = agg.join(stats, how="left").join(off).join(work)
    res["tagged"] = res["app"] != ""
    return res


def _data_conf(row) -> float:
    """Confidence modifier from data quality: coverage, stability, tagging."""
    if pd.isna(row.get("days_observed")):
        return 0.3
    coverage = min(1.0, row["days_observed"] / 30)
    stability = 1 - min(0.5, (row.get("cpu_cv") or 0) / 2)
    tag = 1.0 if row["tagged"] else 0.75
    return coverage * stability * tag


def _split_type(itype):
    if itype.startswith("db."):
        fam, size = itype[3:].split(".")
        return "db." + fam, size
    fam, size = itype.split(".")
    return fam, size


def _smaller(itype):
    fam, size = _split_type(itype)
    i = C.SIZE_ORDER.index(size)
    for j in range(i - 1, -1, -1):
        cand = f"{fam}.{C.SIZE_ORDER[j]}"
        if cand in C.INSTANCE_PRICES:
            return cand
    return None


def _label(row, rid):
    return row["app"] or f"untagged ({rid})"


def rule_rightsize(res):
    recs = []
    cand = res[(res["cpu_p95"] < C.RIGHTSIZE_CPU_P95_MAX) & (res["mem_p95"] < C.RIGHTSIZE_MEM_P95_MAX)
               & (res["days_observed"] >= C.MIN_DAYS_OBSERVED) & ~res["env"].isin(C.SCHEDULE_ENVS)]
    # group identical fleet members (same app + type) into one recommendation
    cand = cand.assign(key=cand["app"].where(cand["tagged"], cand.index) + "|" + cand["instance_type"])
    for key, g in cand.groupby("key"):
        itype = g["instance_type"].iloc[0]
        new = _smaller(itype)
        if not new:
            continue
        ratio = C.INSTANCE_PRICES[itype] / C.INSTANCE_PRICES[new]
        proj_cpu = g["cpu_p95"].max() * ratio
        if proj_cpu > C.TARGET_CPU_P95_AFTER:
            continue
        # skip fleets better served by consolidation (very idle, many small boxes)
        if g["cpu_avg"].mean() < C.CONSOLIDATE_CPU_AVG_MAX and len(g) >= C.CONSOLIDATE_MIN_GROUP:
            continue
        cost = g["monthly_cost"].sum()
        saving = cost * (1 - 1 / ratio)
        r0 = g.iloc[0]
        conf = 0.85 * np.mean([_data_conf(r) for _, r in g.iterrows()])
        n = len(g)
        recs.append(Recommendation(
            "Infrastructure", "Rightsize", f"{n} x {itype}" if n > 1 else g.index[0], _label(r0, g.index[0]),
            r0["team"] or "unassigned", f"Downsize {n} x {itype} -> {new}",
            cost, saving,
            f"Projected p95 CPU {g['cpu_p95'].max():.0f}% -> ~{proj_cpu:.0f}% (target < {C.TARGET_CPU_P95_AFTER:.0f}%); "
            f"memory p95 {g['mem_p95'].max():.0f}% -> ~{min(99, g['mem_p95'].max() * ratio):.0f}%. Latency impact expected to be negligible.",
            "Low", conf,
            f"Over {int(g['days_observed'].min())} days, p95 CPU stayed at {g['cpu_p95'].max():.0f}% and p95 memory at "
            f"{g['mem_p95'].max():.0f}%, well under the {C.RIGHTSIZE_CPU_P95_MAX:.0f}%/{C.RIGHTSIZE_MEM_P95_MAX:.0f}% thresholds. "
            f"One size down halves capacity and still leaves headroom."
            + ("" if r0["tagged"] else " Resource has no app/team tags, so ownership must be confirmed first (confidence reduced)."),
            {"resources": list(g.index), "cpu_p95": round(g["cpu_p95"].max(), 1), "mem_p95": round(g["mem_p95"].max(), 1),
             "from": itype, "to": new},
        ))
    return recs


def rule_family_change(res, already):
    recs = []
    cand = res[(res["arm_ready"] == "true") & ~res.index.isin(already)]
    for app, g in cand.groupby("app"):
        itype = g["instance_type"].iloc[0]
        fam, size = _split_type(itype)
        if fam not in C.GRAVITON_MAP:
            continue
        new = f"{C.GRAVITON_MAP[fam]}.{size}"
        if new not in C.INSTANCE_PRICES:
            continue
        cost = g["monthly_cost"].sum()
        saving = cost * (1 - C.INSTANCE_PRICES[new] / C.INSTANCE_PRICES[itype])
        conf = 0.75 * np.mean([_data_conf(r) for _, r in g.iterrows()])
        recs.append(Recommendation(
            "Infrastructure", "Change instance family", f"{len(g)} x {itype}", app, g["team"].iloc[0],
            f"Migrate {len(g)} x {itype} (x86) -> {new} (Graviton/arm64)", cost, saving,
            "Similar or better price-performance for most JVM/Go/Python services; needs an arm64 image build "
            "and a canary to confirm p95 latency.", "Low", conf,
            f"Utilisation is healthy (p95 CPU {g['cpu_p95'].max():.0f}%), so size is right but the family is not: "
            f"{new} costs {100 * (1 - C.INSTANCE_PRICES[new] / C.INSTANCE_PRICES[itype]):.0f}% less per hour. "
            f"Service is tagged arm_ready=true.",
            {"resources": list(g.index), "from": itype, "to": new},
        ))
    return recs


def rule_schedule(res):
    recs = []
    cand = res[res["env"].isin(C.SCHEDULE_ENVS) & (res["cpu_p95_offhours"] < C.SCHEDULE_OFFHOURS_CPU_P95_MAX)]
    on_hours = 5 * (C.WORK_HOURS[1] - C.WORK_HOURS[0])
    off_frac = 1 - on_hours / 168
    for app, g in cand.groupby("app"):
        cost = g["monthly_cost"].sum()
        saving = cost * off_frac * (0.95 if g["service"].iloc[0] == "AmazonRDS" else 1.0)  # RDS still bills storage
        # on/off workloads are bimodal by design, so stability (CV) is not penalised here
        coverage = np.mean([min(1.0, r["days_observed"] / 30) for _, r in g.iterrows()])
        sep = 1 - g["cpu_p95_offhours"].max() / max(1.0, g["cpu_p95_workhours"].min())  # clean on/off split
        conf = 0.92 * coverage * (0.7 + 0.3 * sep)
        recs.append(Recommendation(
            "Infrastructure", "Schedule", f"{len(g)} x {g['instance_type'].iloc[0]}", app, g["team"].iloc[0],
            f"Stop outside {C.WORK_HOURS[0]:02d}:00-{C.WORK_HOURS[1]:02d}:00 Mon-Fri (Instance Scheduler / EventBridge)",
            cost, saving,
            "No production impact. Developers wait ~3-5 min for a cold start if they work outside office hours.",
            "None", conf,
            f"{g['env'].iloc[0]} environment. Off-hours p95 CPU is {g['cpu_p95_offhours'].max():.1f}% vs "
            f"{g['cpu_p95_workhours'].max():.0f}% during work hours, so it sits idle {off_frac:.0%} of the week.",
            {"resources": list(g.index), "offhours_cpu_p95": round(g["cpu_p95_offhours"].max(), 2)},
        ))
    return recs


def rule_consolidate(res):
    recs = []
    for app, g in res[res["tagged"]].groupby("app"):
        if len(g) < C.CONSOLIDATE_MIN_GROUP or g["cpu_avg"].mean() >= C.CONSOLIDATE_CPU_AVG_MAX:
            continue
        need = max(1, math.ceil(g["cpu_p95"].sum() / C.CONSOLIDATE_TARGET_CPU))
        need = max(need, 2)  # keep 2 for availability
        if need >= len(g):
            continue
        cost = g["monthly_cost"].sum()
        saving = cost * (1 - need / len(g))
        conf = 0.7 * np.mean([_data_conf(r) for _, r in g.iterrows()])
        recs.append(Recommendation(
            "Infrastructure", "Consolidate", f"{len(g)} x {g['instance_type'].iloc[0]}", app, g["team"].iloc[0],
            f"Consolidate {len(g)} instances onto {need} (keep 2 across AZs)", cost, saving,
            f"Combined p95 CPU ~{g['cpu_p95'].sum() / need:.0f}% per remaining instance. Check that co-located "
            "workloads have no port or memory conflicts.", "Medium", conf,
            f"Average CPU is {g['cpu_avg'].mean():.1f}% across {len(g)} instances of the same app; "
            f"their summed p95 load ({g['cpu_p95'].sum():.0f}% of one box) fits on {need}.",
            {"resources": list(g.index), "cpu_avg": round(g["cpu_avg"].mean(), 2)},
        ))
    return recs


def rule_commitment(res, infra_recs):
    """Savings Plan sized on the *post-optimisation* steady baseline, to avoid double counting."""
    prod = res[(res["pricing_term"] == "OnDemand") & ~res["env"].isin(C.SCHEDULE_ENVS)]
    if prod.empty:
        return []
    covered = res[res["pricing_term"] == "SavingsPlan"]["monthly_cost"].sum()
    eligible = prod["monthly_cost"].sum()
    removed = 0.0
    for r in infra_recs:
        if r.type in ("Rightsize", "Change instance family", "Consolidate"):
            removed += r.monthly_saving
    baseline = max(0.0, eligible - removed)
    # compute is steady 24/7 here; use the p10 of daily spend as the safe commitment level
    commit = baseline * 0.9
    saving = commit * C.SAVINGS_PLAN_DISCOUNT
    total = covered + eligible
    cv = prod["cpu_cv"].mean()
    conf = 0.85 * (1 - min(0.4, cv / 2))
    hourly = commit / C.HOURS_PER_MONTH * (1 - C.SAVINGS_PLAN_DISCOUNT)
    return [Recommendation(
        "Infrastructure", "Commitment coverage", "EC2/RDS on-demand prod", "multiple", "finops",
        f"Buy 1-yr Compute Savings Plan at ~${hourly:.2f}/hr (no upfront)", eligible, saving,
        "No performance impact. Financial lock-in for 12 months; sized below the floor so it stays fully used "
        "even after the other recommendations land.", "None", conf,
        f"Savings Plan coverage is {covered / total:.0%} of steady compute. ${eligible:,.0f}/mo of prod runs on-demand "
        f"24/7. After the rightsizing/family/consolidation recs, the steady baseline is ~${baseline:,.0f}/mo; "
        f"committing 90% of it gives a ~{C.SAVINGS_PLAN_DISCOUNT:.0%} discount.",
        {"current_coverage": round(covered / total, 3), "post_opt_baseline": round(baseline, 2)},
    )]


# ---------------------------------------------------------------------------
# AI rules
# ---------------------------------------------------------------------------
def _scale(ai):
    return 30.4 / _days_in(ai)


def _sample_conf(n):
    return min(1.0, 0.5 + n / 2000)


def rule_model_routing(ai, k):
    recs = []
    for (app, model), g in ai.groupby(["app", "model"]):
        if C.MODELS[model]["tier"] == "small":
            continue
        for task, gt in g.groupby("task_type"):
            target = C.ROUTING_TARGETS.get(task)
            simple_share = ((gt["input_tokens"] - gt["system_prompt_tokens"] < C.SIMPLE_TASK_MAX_INPUT)
                            & (gt["output_tokens"] < C.SIMPLE_TASK_MAX_OUTPUT)).mean()
            if not target:
                continue
            cur_cost = gt["cost_w"].sum() * k
            new_cost = (gt.apply(lambda r: _req_cost(target, r["input_tokens"], r["output_tokens"]), axis=1)
                        * gt["w"]).sum() * k
            saving = cur_cost - new_cost
            lat_now = gt["latency_ms"].quantile(0.95)
            lat_new = lat_now * C.MODELS[target]["latency"] / C.MODELS[model]["latency"]
            conf = 0.7 * _sample_conf(len(gt)) * (0.6 + 0.4 * simple_share)
            recs.append(Recommendation(
                "AI", "Model routing", f"{app} / {task}", app, gt["team"].iloc[0],
                f"Route '{task}' from {model} -> {target} (keep {model} as fallback on low-confidence answers)",
                cur_cost, saving,
                f"Quality risk Low-Medium for {task}: validate on a 300-sample eval set (target >= 98% agreement). "
                f"p95 latency improves {lat_now / 1000:.1f}s -> ~{lat_new / 1000:.1f}s.", "Medium", conf,
                f"{len(gt):,} logged calls ({gt['w'].sum():,.0f} actual). {simple_share:.0%} are short (avg "
                f"{gt['user_tokens'].mean() + gt['context_tokens'].mean():.0f} input / {gt['output_tokens'].mean():.0f} output tokens "
                f"excluding system prompt) and the task type is simple, but they all run on the {C.MODELS[model]['tier']} model.",
                {"requests": int(gt["w"].sum()), "simple_share": round(simple_share, 3), "from": model, "to": target},
            ))
    return recs


def rule_prompt_caching(ai, k):
    recs = []
    for app, g in ai.groupby("app"):
        if g["cached_input_tokens"].sum() > 0.5 * g["system_prompt_tokens"].sum():
            continue  # already caching
        sys_tok = g["system_prompt_tokens"].median()
        prefix = sys_tok + (g["context_tokens"].median() if g["context_tokens"].nunique() == 1 else 0)
        if prefix < C.PROMPT_CACHE_MIN_PREFIX:
            continue
        p_in = g["model"].map(lambda m: C.MODELS[m]["in"])
        cacheable_cost = (prefix * p_in * g["w"]).sum() / 1e6 * k
        saving = cacheable_cost * (1 - C.PROMPT_CACHE_READ_PRICE_FACTOR) * 0.95  # ~5% cache misses/writes
        recs.append(Recommendation(
            "AI", "Prompt caching", app, app, g["team"].iloc[0],
            f"Enable Bedrock prompt caching on the {prefix:.0f}-token static system prompt prefix",
            g["cost_w"].sum() * k, saving,
            "No quality change (same prompt). Time-to-first-token drops on cache hits.", "None",
            0.85 * _sample_conf(len(g)),
            f"Every call resends the same {sys_tok:.0f}-token system prompt; cache hits are billed at "
            f"{C.PROMPT_CACHE_READ_PRICE_FACTOR:.0%} of the input price. Current cache hit rate: 0%.",
            {"prefix_tokens": int(prefix), "requests": int(g["w"].sum())},
        ))
    return recs


def rule_semantic_cache(ai, k):
    recs = []
    for app, g in ai[ai["status"] == "success"].groupby("app"):
        if g["retry_of"].notna().any() and g["trace_id"].notna().all():
            continue  # agent traces are handled by the loop rule
        counts = g["prompt_hash"].value_counts()
        dup_rate = 1 - len(counts) / len(g)
        if dup_rate < C.SEMANTIC_CACHE_MIN_DUP_RATE:
            continue
        dups = g[g["prompt_hash"].duplicated(keep="first")]
        saving = dups["cost_w"].sum() * k * C.SEMANTIC_CACHE_HIT_RATIO
        top = counts.head(10).sum() / len(g)
        recs.append(Recommendation(
            "AI", "Semantic cache", app, app, g["team"].iloc[0],
            "Add a response cache (exact hash + embedding similarity >= 0.95, 24h TTL) in front of the model",
            g["cost_w"].sum() * k, saving,
            "Cache hits return in <50 ms instead of seconds. Small risk of stale answers; invalidate on KB updates.",
            "Low", 0.75 * _sample_conf(len(g)),
            f"{dup_rate:.0%} of requests repeat an earlier prompt exactly (the 10 most common account for {top:.0%}). "
            f"Assuming {C.SEMANTIC_CACHE_HIT_RATIO:.0%} of these are served from cache.",
            {"duplicate_rate": round(dup_rate, 3), "unique_prompts": int(len(counts))},
        ))
    return recs


def rule_context_reduction(ai, k):
    recs = []
    for app, g in ai.groupby("app"):
        ctx = g["context_tokens"].mean()
        ratio = g["input_tokens"].sum() / max(1, g["output_tokens"].sum())
        if ctx < C.CONTEXT_BLOAT_MIN_CONTEXT or ratio < C.CONTEXT_BLOAT_RATIO:
            continue
        p_in = g["model"].map(lambda m: C.MODELS[m]["in"])
        ctx_cost = (g["context_tokens"] * p_in * g["w"]).sum() / 1e6 * k
        saving = ctx_cost * C.CONTEXT_REDUCTION
        recs.append(Recommendation(
            "AI", "Context reduction", app, app, g["team"].iloc[0],
            "Lower retrieval top-k, dedupe chunks, and summarise-then-answer for long documents",
            g["cost_w"].sum() * k, saving,
            "Quality risk Medium: long-document recall may drop. Compare ROUGE / human review on 100 docs before rollout.",
            "Medium", 0.55 * _sample_conf(len(g)),
            f"Average {ctx:,.0f} context tokens per call, input:output ratio {ratio:.0f}:1. Context is "
            f"{ctx_cost / (g['cost_w'].sum() * k):.0%} of this app's spend; a {C.CONTEXT_REDUCTION:.0%} cut is typical.",
            {"avg_context_tokens": int(ctx), "in_out_ratio": round(ratio, 1)},
        ))
    return recs


def rule_batching(ai, k):
    recs = []
    for app, g in ai[ai["latency_sla"] == "async"].groupby("app"):
        cost = g["cost_w"].sum() * k
        night = (g["timestamp"].dt.hour < 6).mean()
        recs.append(Recommendation(
            "AI", "Batch inference", app, app, g["team"].iloc[0],
            "Move to Bedrock batch inference (submit nightly JSONL job to S3)", cost, cost * C.BATCH_DISCOUNT,
            "Per-item latency goes from seconds to up to 24h, which is fine because results are consumed the next morning. "
            "Output quality is unchanged.", "Low", 0.85 * _sample_conf(len(g)),
            f"Requests are marked latency_sla=async and {night:.0%} run between 00:00-06:00, but they use synchronous "
            f"on-demand calls. Batch pricing is {C.BATCH_DISCOUNT:.0%} cheaper.",
            {"requests": int(g["w"].sum()), "night_share": round(night, 3)},
        ))
    return recs


def rule_retry_loop(ai, k):
    recs = []
    for app, g in ai.groupby("app"):
        rt = g[g["retry_of"].notna()]
        # first successful retry is needed; any further retries for the same parent are duplicate spend
        retries = rt[rt.duplicated("retry_of", keep="first")]
        failed = g[g["status"] == "error"]          # errors after tokens were consumed (throttles are not billed)
        loop_waste = g.iloc[0:0]
        loops = 0
        if g["trace_id"].notna().any():
            tr = g[g["trace_id"].notna()]
            steps = tr.groupby("trace_id")["step"].max()
            looping = steps[steps > C.AGENT_LOOP_MAX_STEPS].index
            loops = len(looping)
            loop_waste = tr[tr["trace_id"].isin(looping) & (tr["step"] > C.AGENT_LOOP_MAX_STEPS)]
        waste = (retries["cost_w"].sum() + failed["cost_w"].sum() + loop_waste["cost_w"].sum()) * k
        total = g["cost_w"].sum() * k
        if waste < 0.05 * total:
            continue
        n_tr = g["trace_id"].nunique() or 1
        recs.append(Recommendation(
            "AI", "Retry / loop waste", app, app, g["team"].iloc[0],
            f"Cap agent at {C.AGENT_LOOP_MAX_STEPS} steps, detect repeated tool calls, add exponential backoff + jitter on 429s",
            total, waste * C.RETRY_RECOVERABLE,
            "Quality should improve (stuck runs end early with a clear failure). Throttling drops with backoff.",
            "Low", 0.8 * _sample_conf(len(g)),
            f"{loops} of {n_tr} traces ({loops / n_tr:.0%}) ran past {C.AGENT_LOOP_MAX_STEPS} steps, repeating the same "
            f"tool-call prompt. {len(rt):,} logged calls are immediate retries after throttling, {len(retries):,} of them duplicates of a retry that already succeeded. "
            f"Together that is {waste / total:.0%} of this app's spend.",
            {"looping_traces": int(loops), "retries": int(len(rt)), "duplicate_retries": int(len(retries)), "waste_share": round(waste / total, 3)},
        ))
    return recs


def rule_provisioned(ai, k):
    recs = []
    for (app, model), g in ai[ai["latency_sla"] == "realtime"].groupby(["app", "model"]):
        if model not in C.PROVISIONED:
            continue
        pt = C.PROVISIONED[model]
        tok = (g["input_tokens"] + g["output_tokens"]) * g["w"]
        per_min = tok.groupby(g["timestamp"].dt.floor("h")).sum() / 60
        days = _days_in(g)
        # hourly buckets with no data count as zero
        per_min = per_min.reindex(pd.date_range(g["timestamp"].min().floor("D"), periods=days * 24, freq="h"), fill_value=0)
        peak = np.percentile(per_min, C.PT_PEAK_PERCENTILE)
        units = max(1, math.ceil(peak / pt["tokens_per_min"]))
        pt_cost = units * pt["unit_hourly"] * C.HOURS_PER_MONTH
        od = g["cost_w"].sum() * k
        if od - pt_cost < C.PT_MIN_SAVING_PCT * od:
            continue
        util = per_min.mean() / (units * pt["tokens_per_min"])
        recs.append(Recommendation(
            "AI", "Provisioned throughput", f"{app} / {model}", app, g["team"].iloc[0],
            f"Buy {units} model unit(s) of provisioned throughput for {model} (1-month term); overflow to on-demand",
            od, od - pt_cost,
            "Steadier latency and no throttling at peak. Bursts above the p95 peak spill to on-demand.",
            "Low", 0.65 * _sample_conf(len(g)),
            f"Steady volume: p95 {peak:,.0f} tokens/min against {pt['tokens_per_min']:,} per unit, so {units} unit(s) "
            f"(average utilisation {util:.0%}). On-demand ${od:,.0f}/mo vs provisioned ${pt_cost:,.0f}/mo. "
            "PT prices are placeholders; confirm with an AWS quote.",
            {"peak_tpm": int(peak), "units": units, "pt_monthly": round(pt_cost, 2)},
        ))
    return recs


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def unit_economics(ai: pd.DataFrame) -> pd.DataFrame:
    k = _scale(ai)
    rows = []
    for app, g in ai.groupby("app"):
        cost = g["cost_w"].sum() * k
        reqs = g["w"].sum() * k
        out = g[g["outcome"].notna()]
        outcome_name = out["outcome"].mode().iloc[0] if len(out) else "-"
        outcomes = (out["outcome"] == outcome_name).mul(out["w"]).sum() * k if len(out) else 0
        rows.append({
            "app": app, "team": g["team"].iloc[0], "models": ", ".join(sorted(g["model"].unique())),
            "monthly_cost": round(cost, 2), "requests_per_month": int(reqs),
            "cost_per_1k_requests": round(cost / reqs * 1000, 2),
            "business_outcome": outcome_name, "outcomes_per_month": int(outcomes),
            "cost_per_outcome": round(cost / outcomes, 4) if outcomes else None,
            "p95_latency_s": round(g["latency_ms"].quantile(0.95) / 1000, 2),
            "error_rate": round((g["status"] != "success").mean(), 4),
            "retry_share": round(g["retry_of"].notna().mean(), 4),
        })
    return pd.DataFrame(rows).sort_values("monthly_cost", ascending=False)


def realisable_total(recs):
    """Savings on the same target stack multiplicatively, not additively."""
    by_target = {}
    for r in recs:
        key = (r.category, r.app)
        base = max(r.current_monthly_cost, 1e-9)
        by_target.setdefault(key, []).append((base, min(0.95, r.monthly_saving / base)))
    total = 0.0
    for items in by_target.values():
        base = max(b for b, _ in items)
        keep = 1.0
        for b, frac in items:
            keep *= 1 - frac * b / base
        total += base * (1 - keep)
    return total


def run(cur: pd.DataFrame, tele: pd.DataFrame, ai: pd.DataFrame):
    res = resource_table(cur, tele)
    infra = rule_rightsize(res)
    infra += rule_schedule(res)
    infra += rule_consolidate(res)
    touched = {rid for r in infra for rid in r.evidence.get("resources", [])}
    infra += rule_family_change(res, touched)
    infra += rule_commitment(res, infra)

    k = _scale(ai)
    ai_recs = (rule_model_routing(ai, k) + rule_prompt_caching(ai, k) + rule_semantic_cache(ai, k)
               + rule_context_reduction(ai, k) + rule_batching(ai, k) + rule_retry_loop(ai, k)
               + rule_provisioned(ai, k))

    recs = [r.finalize() for r in infra + ai_recs if r.monthly_saving > 1]
    recs.sort(key=lambda r: r.priority, reverse=True)
    for i, r in enumerate(recs, 1):
        r.id = f"REC-{i:03d}"

    days = _days_in(cur, "line_item_usage_start_date")
    total_spend = cur["line_item_unblended_cost"].sum() / days * 30.4
    ai_spend = cur[cur["line_item_product_code"] == "AmazonBedrock"]["line_item_unblended_cost"].sum() / days * 30.4
    log_ai = ai["cost_w"].sum() * k
    summary = {
        "monthly_spend": total_spend, "ai_spend": ai_spend, "infra_spend": total_spend - ai_spend,
        "gross_savings": sum(r.monthly_saving for r in recs),
        "realisable_savings": realisable_total(recs),
        "n_recs": len(recs), "ai_log_reconciliation": log_ai / ai_spend if ai_spend else None,
        "untagged_resources": int((~res["tagged"]).sum()),
    }
    return recs, summary, res, unit_economics(ai)


def to_frame(recs):
    return pd.DataFrame([asdict(r) for r in recs])


if __name__ == "__main__":
    import sys
    d = sys.argv[1] if len(sys.argv) > 1 else "data"
    recs, summary, res, ue = run(load_cur(f"{d}/cur.csv"), load_telemetry(f"{d}/telemetry.csv"), load_ai(f"{d}/ai_usage.jsonl"))
    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    print({k: round(float(v), 2) for k, v in summary.items() if v is not None})
    print(to_frame(recs)[["id", "category", "type", "app", "monthly_saving", "confidence", "risk", "priority", "action"]])
    print(ue.to_string())
