"""
Pricing tables, thresholds and assumptions used by the engine.

All prices are illustrative us-east-1 list prices (USD) for the prototype.
In production these come from the AWS Price List API / Bedrock pricing page,
and the provisioned-throughput numbers from an AWS quote.
"""

HOURS_PER_MONTH = 730

# ---------------- Infrastructure ----------------
# On-demand $/hour
INSTANCE_PRICES = {
    # general purpose x86
    "m5.large": 0.096, "m5.xlarge": 0.192, "m5.2xlarge": 0.384, "m5.4xlarge": 0.768,
    # general purpose Graviton (arm64)
    "m6g.large": 0.077, "m6g.xlarge": 0.154, "m6g.2xlarge": 0.308, "m6g.4xlarge": 0.616,
    # compute optimised
    "c5.large": 0.085, "c5.xlarge": 0.17, "c5.2xlarge": 0.34, "c5.4xlarge": 0.68,
    "c6g.large": 0.068, "c6g.xlarge": 0.136, "c6g.2xlarge": 0.272,
    # burstable
    "t3.medium": 0.0416, "t3.large": 0.0832, "t3.xlarge": 0.1664,
    # RDS
    "db.r5.large": 0.25, "db.r5.xlarge": 0.50, "db.r5.2xlarge": 1.00,
}

# Size ladder inside a family (used for rightsizing one step down)
SIZE_ORDER = ["medium", "large", "xlarge", "2xlarge", "4xlarge"]

# x86 family -> Graviton equivalent (instance family change)
GRAVITON_MAP = {"m5": "m6g", "c5": "c6g"}

# Rightsizing / scheduling / consolidation thresholds
RIGHTSIZE_CPU_P95_MAX = 35.0      # % p95 CPU over the window
RIGHTSIZE_MEM_P95_MAX = 45.0      # % p95 memory
TARGET_CPU_P95_AFTER = 70.0       # must stay below this after downsizing
SCHEDULE_OFFHOURS_CPU_P95_MAX = 5.0
SCHEDULE_ENVS = {"dev", "staging", "test"}
WORK_HOURS = (9, 20)              # 09:00-20:00 local, Mon-Fri
CONSOLIDATE_CPU_AVG_MAX = 10.0
CONSOLIDATE_MIN_GROUP = 3
CONSOLIDATE_TARGET_CPU = 60.0
MIN_DAYS_OBSERVED = 14

# Commitments (1-yr Compute Savings Plan, no upfront) – blended discount
SAVINGS_PLAN_DISCOUNT = 0.27
SAVINGS_PLAN_BASELINE_PERCENTILE = 10   # commit to the p10 hourly on-demand spend

# ---------------- AI / Bedrock ----------------
# $ per 1M tokens (input, output) and a relative latency factor (1.0 = Sonnet)
MODELS = {
    "claude-opus-4":     {"in": 15.00, "out": 75.00, "tier": "premium", "latency": 1.8},
    "claude-sonnet-4":   {"in": 3.00,  "out": 15.00, "tier": "standard", "latency": 1.0},
    "claude-haiku-3.5":  {"in": 0.80,  "out": 4.00,  "tier": "small", "latency": 0.45},
    "amazon-nova-micro": {"in": 0.035, "out": 0.14,  "tier": "small", "latency": 0.35},
}

# Cheapest model considered "good enough" per task type (from offline evals)
ROUTING_TARGETS = {
    "intent_classification": "claude-haiku-3.5",
    "faq_answer": "claude-haiku-3.5",
    "extraction": "claude-haiku-3.5",
}
SIMPLE_TASK_MAX_INPUT = 2500   # tokens; heuristic fallback when task_type missing
SIMPLE_TASK_MAX_OUTPUT = 300

PROMPT_CACHE_READ_PRICE_FACTOR = 0.10   # cached input billed at 10% of input price
PROMPT_CACHE_WRITE_PREMIUM = 0.25       # cache writes cost +25%
PROMPT_CACHE_MIN_PREFIX = 1024          # Bedrock minimum cacheable prefix (tokens)
SEMANTIC_CACHE_HIT_RATIO = 0.80         # share of duplicate requests a cache would actually serve
SEMANTIC_CACHE_MIN_DUP_RATE = 0.20

CONTEXT_BLOAT_MIN_CONTEXT = 20000       # tokens of retrieved context per call
CONTEXT_BLOAT_RATIO = 30                # input/output token ratio
CONTEXT_REDUCTION = 0.40                # expected cut from top-k tuning / summarise-then-answer

BATCH_DISCOUNT = 0.50                   # Bedrock batch inference vs on-demand

AGENT_LOOP_MAX_STEPS = 8                # steps beyond this in one trace = loop waste
RETRY_RECOVERABLE = 0.80                # share of retry/loop waste a fix removes

# Provisioned throughput – PLACEHOLDER values, replace with AWS quote
PROVISIONED = {
    "claude-sonnet-4": {"unit_hourly": 7.0, "tokens_per_min": 100_000},
    "claude-haiku-3.5": {"unit_hourly": 3.0, "tokens_per_min": 150_000},
}
PT_PEAK_PERCENTILE = 95
PT_MIN_SAVING_PCT = 0.10

# ---------------- Scoring ----------------
# Operational / quality risk per recommendation type (0 = none, 1 = very risky)
RISK = {
    "Rightsize": 0.25, "Change instance family": 0.30, "Schedule": 0.10,
    "Consolidate": 0.35, "Commitment coverage": 0.20,
    "Model routing": 0.35, "Prompt caching": 0.05, "Semantic cache": 0.20,
    "Context reduction": 0.30, "Batch inference": 0.10,
    "Retry / loop waste": 0.10, "Provisioned throughput": 0.30,
}
