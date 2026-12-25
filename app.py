"""
SpendSense: cost x performance recommendation dashboard.
Run:  streamlit run app.py
"""
import io
import json
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine as E

st.set_page_config(page_title="SpendSense: Cloud & AI Cost Optimizer", layout="wide")

INFRA, AI = "#257de0", "#f47230"          # categorical slots 1 and 2
CAT_COLOR = {"Infrastructure": INFRA, "AI": AI}
HERE = os.path.dirname(os.path.abspath(__file__))

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetricValue"] {font-size: 1.7rem;}
.rec-meta {color:#666; font-size:0.85rem;}
.pill {display:inline-block; padding:1px 8px; border-radius:10px; font-size:0.75rem; font-weight:600;
       border:1px solid #ccc; margin-right:6px;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner="Ingesting CUR, telemetry and AI usage logs...")
def analyse(cur_bytes, tele_bytes, ai_bytes):
    cur = E.load_cur(io.BytesIO(cur_bytes))
    tele = E.load_telemetry(io.BytesIO(tele_bytes))
    ai = E.load_ai(io.BytesIO(ai_bytes))
    recs, summary, res, ue = E.run(cur, tele, ai)
    spend = (cur.assign(service=cur["line_item_product_code"])
             .groupby("service")["line_item_unblended_cost"].sum().sort_values())
    team = cur.assign(team=cur["resource_tags_user_team"].replace("", "untagged")) \
              .groupby("team")["line_item_unblended_cost"].sum().sort_values()
    days = max(1, cur["line_item_usage_start_date"].dt.normalize().nunique())
    return (E.to_frame(recs), summary, res.reset_index().rename(columns={"line_item_resource_id": "resource_id"}),
            ue, spend / days * 30.4, team / days * 30.4,
            {"cur": len(cur), "tele": len(tele), "ai": len(ai), "days": days})


def read(p):
    with open(p, "rb") as f:
        return f.read()


with st.sidebar:
    st.header("Data sources")
    src = st.radio("Input", ["Sample month (Nov 2026)", "Upload files"], label_visibility="collapsed")
    if src == "Upload files":
        f_cur = st.file_uploader("CUR export (.csv)", type="csv")
        f_tel = st.file_uploader("Telemetry export (.csv)", type="csv")
        f_ai = st.file_uploader("AI gateway logs (.jsonl)", type=["jsonl", "json"])
        if not (f_cur and f_tel and f_ai):
            st.info("Upload all three files to run the analysis.")
            st.stop()
        blobs = (f_cur.getvalue(), f_tel.getvalue(), f_ai.getvalue())
    else:
        d = os.path.join(HERE, "data")
        if not os.path.exists(os.path.join(d, "cur.csv")):
            import subprocess, sys
            subprocess.run([sys.executable, os.path.join(HERE, "generate_data.py"), "--out", d], check=True)
        blobs = (read(f"{d}/cur.csv"), read(f"{d}/telemetry.csv"), read(f"{d}/ai_usage.jsonl"))

recs, summary, res, ue, spend, team_spend, counts = analyse(*blobs)

if "decisions" not in st.session_state:
    st.session_state.decisions = {}
recs["status"] = recs["id"].map(st.session_state.decisions).fillna("Proposed")

with st.sidebar:
    st.caption(f"{counts['cur']:,} CUR line items · {counts['tele']:,} telemetry points · "
               f"{counts['ai']:,} AI log records · {counts['days']} days")
    st.header("Filters")
    cats = st.multiselect("Category", ["Infrastructure", "AI"], default=["Infrastructure", "AI"])
    types = st.multiselect("Recommendation type", sorted(recs["type"].unique()))
    teams = st.multiselect("Team", sorted(recs["team"].unique()))
    min_conf = st.slider("Minimum confidence", 0.0, 1.0, 0.0, 0.05)
    status_f = st.multiselect("Status", ["Proposed", "Accepted", "Rejected"], default=["Proposed", "Accepted", "Rejected"])

view = recs[recs["category"].isin(cats) & (recs["confidence"] >= min_conf) & recs["status"].isin(status_f)]
if types:
    view = view[view["type"].isin(types)]
if teams:
    view = view[view["team"].isin(teams)]

# ---------------------------------------------------------------- header
st.title("SpendSense")
st.caption("Cost × performance recommendations for AWS infrastructure and AI workloads. "
           "Ranked by priority = monthly saving × confidence × (1 − risk).")

acc = recs[recs["status"] == "Accepted"]["monthly_saving"].sum()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Monthly spend", f"${summary['monthly_spend']:,.0f}")
c2.metric("AI share of spend", f"{summary['ai_spend'] / summary['monthly_spend']:.0%}",
          help=f"Bedrock ${summary['ai_spend']:,.0f}/mo; infrastructure ${summary['infra_spend']:,.0f}/mo")
c3.metric("Realisable savings", f"${summary['realisable_savings']:,.0f}/mo",
          f"{summary['realisable_savings'] / summary['monthly_spend']:.0%} of spend", delta_color="off", delta_arrow="off",
          help="Overlapping recommendations on the same target are stacked multiplicatively, "
               f"not added (gross sum ${summary['gross_savings']:,.0f}).")
c4.metric("Recommendations", summary["n_recs"])
c5.metric("Accepted so far", f"${acc:,.0f}/mo")

tab_rec, tab_spend, tab_ai, tab_res, tab_dec = st.tabs(
    ["Ranked recommendations", "Spend overview", "AI unit economics", "Resource evidence", "Decisions & export"])

# ---------------------------------------------------------------- recommendations
with tab_rec:
    if view.empty:
        st.info("No recommendations match the filters.")
    else:
        top = view.sort_values("priority").tail(15)
        fig = go.Figure()
        for cat in ["Infrastructure", "AI"]:
            sub = top[top["category"] == cat]
            fig.add_bar(y=sub["id"] + "  " + sub["type"] + " · " + sub["app"], x=sub["monthly_saving"],
                        orientation="h", name=cat, marker=dict(color=CAT_COLOR[cat], cornerradius=4),
                        customdata=sub[["confidence", "priority"]].values,
                        hovertemplate="%{y}<br>Saving $%{x:,.0f}/mo<br>Confidence %{customdata[0]:.2f}"
                                      "<br>Priority %{customdata[1]:,.0f}<extra></extra>")
        order = list(top["id"] + "  " + top["type"] + " · " + top["app"])
        fig.update_layout(height=34 * len(top) + 90, margin=dict(l=10, r=10, t=30, b=10), bargap=0.35,
                          barmode="overlay", yaxis=dict(categoryorder="array", categoryarray=order),
                          xaxis=dict(title="Estimated monthly saving (USD)", tickprefix="$", gridcolor="#eee"),
                          legend=dict(orientation="h", y=1.04, x=0), plot_bgcolor="white",
                          title=dict(text="Ranked by priority (top at top)", font=dict(size=13)))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        st.subheader("Review queue")
        for _, r in view.sort_values("priority", ascending=False).iterrows():
            badge = {"Accepted": "✅ ", "Rejected": "❌ "}.get(r["status"], "")
            head = (f"{badge}**{r['id']} · {r['type']}** · {r['app']}  —  "
                    f"save **${r['monthly_saving']:,.0f}/mo** · confidence {r['confidence']:.2f}")
            with st.expander(head):
                st.markdown(f"<span class='pill' style='border-color:{CAT_COLOR[r['category']]}'>{r['category']}</span>"
                            f"<span class='pill'>Team: {r['team']}</span>"
                            f"<span class='pill'>Target: {r['target']}</span>"
                            f"<span class='pill'>Impact: {r['impact_level']}</span>"
                            f"<span class='pill'>Risk: {r['risk']:.2f}</span>", unsafe_allow_html=True)
                st.markdown(f"**Action:** {r['action']}")
                a, b, c = st.columns(3)
                a.metric("Current cost", f"${r['current_monthly_cost']:,.0f}/mo")
                b.metric("Est. saving", f"${r['monthly_saving']:,.0f}/mo",
                         f"{r['monthly_saving'] / max(r['current_monthly_cost'], 1):.0%} of target cost", delta_color="off", delta_arrow="off")
                c.metric("Priority score", f"{r['priority']:,.0f}")
                st.markdown(f"**Performance / quality impact:** {r['impact']}")
                st.markdown(f"**Rationale:** {r['rationale']}")
                with st.popover("Evidence (raw)"):
                    st.json(r["evidence"])
                x, y, z = st.columns([1, 1, 4])
                if x.button("Accept", key=f"a{r['id']}", type="primary"):
                    st.session_state.decisions[r["id"]] = "Accepted"
                    st.rerun()
                if y.button("Reject", key=f"r{r['id']}"):
                    st.session_state.decisions[r["id"]] = "Rejected"
                    st.rerun()

# ---------------------------------------------------------------- spend
with tab_spend:
    l, r = st.columns(2)
    svc_color = [AI if s == "AmazonBedrock" else INFRA if s in ("AmazonEC2", "AmazonRDS") else "#9a9a9a" for s in spend.index]
    f1 = go.Figure(go.Bar(y=spend.index, x=spend.values, orientation="h", marker=dict(color=svc_color, cornerradius=4),
                          hovertemplate="%{y}: $%{x:,.0f}/mo<extra></extra>", text=[f"${v:,.0f}" for v in spend.values],
                          textposition="outside", cliponaxis=False))
    f1.update_layout(title="Monthly spend by service", height=330, plot_bgcolor="white", margin=dict(l=10, r=60, t=40, b=10),
                     xaxis=dict(tickprefix="$", gridcolor="#eee"))
    l.plotly_chart(f1, width="stretch", config={"displayModeBar": False})
    f2 = go.Figure(go.Bar(y=team_spend.index, x=team_spend.values, orientation="h",
                          marker=dict(color=INFRA, cornerradius=4), text=[f"${v:,.0f}" for v in team_spend.values],
                          textposition="outside", cliponaxis=False, hovertemplate="%{y}: $%{x:,.0f}/mo<extra></extra>"))
    f2.update_layout(title="Monthly spend by owning team (from tags)", height=330, plot_bgcolor="white",
                     margin=dict(l=10, r=60, t=40, b=10), xaxis=dict(tickprefix="$", gridcolor="#eee"))
    r.plotly_chart(f2, width="stretch", config={"displayModeBar": False})
    rec_pct = summary["ai_log_reconciliation"]
    st.info(f"AI cost reconciliation: gateway logs explain **{rec_pct:.0%}** of the Bedrock spend in CUR. "
            f"{summary['untagged_resources']} compute resource(s) have no owner tags; their recommendations get lower confidence.")

# ---------------------------------------------------------------- AI unit economics
with tab_ai:
    st.markdown("Cost per unit of business outcome, joined from gateway logs (tokens, model, latency, outcome).")
    st.dataframe(ue, hide_index=True, width="stretch", column_config={
        "monthly_cost": st.column_config.NumberColumn("Monthly cost", format="dollar"),
        "requests_per_month": st.column_config.NumberColumn("Requests / mo", format="localized"),
        "cost_per_1k_requests": st.column_config.NumberColumn("$ / 1k requests", format="$%.2f"),
        "cost_per_outcome": st.column_config.NumberColumn("$ / outcome", format="$%.4f"),
        "outcomes_per_month": st.column_config.NumberColumn("Outcomes / mo", format="localized"),
        "p95_latency_s": st.column_config.NumberColumn("p95 latency (s)"),
        "error_rate": st.column_config.NumberColumn("Error rate", format="percent"),
        "retry_share": st.column_config.NumberColumn("Retry share", format="percent"),
    })

# ---------------------------------------------------------------- resources
with tab_res:
    st.markdown("CUR cost joined to telemetry per resource (30-day window).")
    cols = ["resource_id", "app", "team", "env", "service", "instance_type", "pricing_term", "monthly_cost",
            "cpu_avg", "cpu_p95", "mem_p95", "cpu_p95_offhours", "lat_p95", "days_observed"]
    st.dataframe(res[cols].sort_values("monthly_cost", ascending=False).round(1), hide_index=True,
                 width="stretch", column_config={
                     "monthly_cost": st.column_config.NumberColumn("Monthly cost", format="dollar")})

# ---------------------------------------------------------------- decisions
with tab_dec:
    dec = recs[recs["status"] != "Proposed"]
    st.markdown(f"**{len(dec)}** decisions recorded · accepted savings **${acc:,.0f}/mo**. "
                "In production, decisions feed back into thresholds and confidence (rejected rule types are down-weighted).")
    st.dataframe(dec[["id", "status", "type", "app", "team", "monthly_saving", "confidence", "action"]],
                 hide_index=True, width="stretch")
    out = recs.drop(columns=["evidence"]).assign(evidence=recs["evidence"].map(json.dumps))
    a, b = st.columns(2)
    a.download_button("Download all recommendations (CSV)", out.to_csv(index=False), "recommendations.csv", "text/csv")
    b.download_button("Download as JSON (for Jira / ticketing)", recs.to_json(orient="records", indent=2),
                      "recommendations.json", "application/json")
