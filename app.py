"""
Marketplace Operations Demo Dashboard
=====================================
Portfolio demonstration of operating patterns transferable across marketplaces:
fleet management, key account management, supplier relationships, B2B platforms.

Built on synthetic data (MarketCo, fictional EU marketplace). Demonstrates four
operating principles through interactive analysis:

  1. Diagnose before levering    — segment what looks like one problem into mechanisms
  2. Grow with discipline        — market selection through explicit filter gates
  3. Partner accountability      — tier classification + structured commercial action
  4. Quality economics           — penalty-adjusted contribution per unit

Author: Jorge Aguilar
Portfolio: https://portfolio.j-l-aguilar-salas.workers.dev/
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Marketplace Operations · Demo Dashboard",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Operational palette — readable, professional, not flashy
COLOR_INK = "#1F2937"
COLOR_MUTED = "#6B7280"
COLOR_BAD = "#991B1B"
COLOR_WARN = "#B45309"
COLOR_GOOD = "#065F46"
COLOR_ACCENT = "#1E40AF"
COLOR_PANEL = "#F3F4F6"
COLOR_PANEL_DARK = "#E5E7EB"
COLOR_BG = "#FFFFFF"

# Tier thresholds (same logic as the original work, generalized)
TIER_THRESHOLDS = {"D": 15.0, "C": 8.0, "B": 3.0}
TIER_COLORS = {"A": COLOR_GOOD, "B": "#0E7490", "C": COLOR_WARN, "D": COLOR_BAD}

DATA_PATH = Path(__file__).parent / "marketco_data.csv"


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Load the synthetic dataset and prepare derived columns."""
    df = pd.read_csv(DATA_PATH, parse_dates=["booking_date", "service_date"])

    # Derived flags
    df["is_failed"] = df["outcome"] == "failed"
    df["is_completed"] = df["outcome"] == "completed"
    df["is_zero_km"] = (df["is_failed"]) & (df["distance_km"] == 0)
    df["is_some_km"] = (df["is_failed"]) & (df["distance_km"] > 0)
    df["is_late"] = df["arrival_delta_min"] > 15
    df["has_rating"] = df["customer_rating"].notna()
    df["low_rating"] = (df["customer_rating"].notna()) & (df["customer_rating"] < 5)
    df["contribution"] = df["service_value"] - df["partner_payout"]
    df["is_short_lead"] = df["lead_time_hr"] < 2

    return df


def assign_tier(failure_rate: float) -> str:
    if pd.isna(failure_rate):
        return "—"
    if failure_rate >= TIER_THRESHOLDS["D"]:
        return "D"
    if failure_rate >= TIER_THRESHOLDS["C"]:
        return "C"
    if failure_rate >= TIER_THRESHOLDS["B"]:
        return "B"
    return "A"


# ============================================================
# UI HELPERS
# ============================================================

def kpi_card(label: str, value: str, sub: str = "", color: str = COLOR_INK):
    st.markdown(f"""
        <div style="background: {COLOR_BG}; border: 1px solid {COLOR_PANEL_DARK};
                    border-left: 4px solid {color}; padding: 14px 18px; border-radius: 4px; height: 100%;">
            <div style="color: {COLOR_MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 1px; text-transform: uppercase;">{label}</div>
            <div style="color: {color}; font-size: 28px; font-weight: 700; margin-top: 4px; font-feature-settings: 'tnum';">{value}</div>
            <div style="color: {COLOR_MUTED}; font-size: 12px; margin-top: 4px;">{sub}</div>
        </div>
    """, unsafe_allow_html=True)


def section_header(title: str, subtitle: str = ""):
    st.markdown(f"""
        <div style="margin: 28px 0 16px 0; padding-bottom: 8px; border-bottom: 2px solid {COLOR_INK};">
            <div style="font-size: 22px; font-weight: 700; color: {COLOR_INK};">{title}</div>
            {f'<div style="font-size: 13px; color: {COLOR_MUTED}; margin-top: 4px; font-style: italic;">{subtitle}</div>' if subtitle else ''}
        </div>
    """, unsafe_allow_html=True)


def pattern_translation(domain_shown: str, transferable_to: str, principle: str):
    """The transferability strip that appears at the top of each tab."""
    st.markdown(f"""
        <div style="background: {COLOR_PANEL}; border-left: 4px solid {COLOR_ACCENT};
                    padding: 14px 18px; border-radius: 3px; margin: 6px 0 20px 0;">
            <div style="font-size: 10px; font-weight: 700; color: {COLOR_ACCENT};
                        letter-spacing: 2px; margin-bottom: 8px;">PATTERN TRANSLATION</div>
            <div style="display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 16px; font-size: 12px;">
                <div>
                    <div style="color: {COLOR_MUTED}; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; font-size: 10px;">Principle</div>
                    <div style="color: {COLOR_INK}; margin-top: 4px;">{principle}</div>
                </div>
                <div>
                    <div style="color: {COLOR_MUTED}; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; font-size: 10px;">Domain shown</div>
                    <div style="color: {COLOR_INK}; margin-top: 4px;">{domain_shown}</div>
                </div>
                <div>
                    <div style="color: {COLOR_MUTED}; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; font-size: 10px;">Applies equally to</div>
                    <div style="color: {COLOR_INK}; margin-top: 4px;">{transferable_to}</div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)


def tier_pill(tier: str) -> str:
    color = TIER_COLORS.get(tier, COLOR_MUTED)
    label = {"A": "A · Standard", "B": "B · Monitor", "C": "C · Improve", "D": "D · Review"}.get(tier, tier)
    return f'<span style="background:{color};color:#FFF;padding:2px 8px;border-radius:3px;font-size:11px;font-weight:600;letter-spacing:0.5px;">{label}</span>'


def value_gradient(value: float, vmin: float, vmax: float, palette: str = "red") -> str:
    """
    Return a CSS background-color style for a numeric value, scaled vmin→vmax.
    Functional color: cell intensity scales with the value being measured.
    palette: 'red' (low=light, high=dark red), 'green' (reversed: high=dark green),
             'blue' (low=light, high=dark blue).
    """
    if pd.isna(value):
        return ""
    if vmax == vmin:
        intensity = 0.5
    else:
        intensity = max(0.0, min(1.0, (value - vmin) / (vmax - vmin)))
    if palette == "red":
        # light red (#FEE2E2) → dark red (#991B1B)
        r = int(254 + (153 - 254) * intensity)
        g = int(226 + (27 - 226) * intensity)
        b = int(226 + (27 - 226) * intensity)
    elif palette == "green":
        # light green (#D1FAE5) → dark green (#065F46)
        r = int(209 + (6 - 209) * intensity)
        g = int(250 + (95 - 250) * intensity)
        b = int(229 + (70 - 229) * intensity)
    elif palette == "blue":
        # light blue (#DBEAFE) → dark blue (#1E40AF)
        r = int(219 + (30 - 219) * intensity)
        g = int(234 + (64 - 234) * intensity)
        b = int(254 + (175 - 254) * intensity)
    else:
        return ""
    text_color = "#1F2937" if intensity < 0.55 else "#FFFFFF"
    return f"background-color: rgb({r},{g},{b}); color: {text_color};"


# ============================================================
# LOAD + GLOBAL CONTEXT
# ============================================================

df = load_data()

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(f"""
        <div style="font-size: 20px; font-weight: 700; color: {COLOR_INK};">MARKETPLACE OPS</div>
        <div style="font-size: 11px; color: {COLOR_MUTED}; letter-spacing: 1px; text-transform: uppercase; margin-top: 4px;">Demo Dashboard · Portfolio</div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("**Built by Jorge Aguilar**")
    st.caption("Operations & GTM Leader · Berlin · EMEA")
    st.markdown("[Portfolio →](https://portfolio.j-l-aguilar-salas.workers.dev/)")
    st.markdown("[LinkedIn →](https://www.linkedin.com/in/jorge-aguilar-ops/)")

    st.markdown("---")

    st.markdown("**About this demo**")
    st.caption(
        "Synthetic dataset (25,000 records · fictional MarketCo · 11 cities · 80 partners · Q1 2025). "
        "Demonstrates four operating principles transferable across marketplaces, fleet operations, "
        "and key account management."
    )

    st.markdown("---")
    st.subheader("Filters")

    cities = st.multiselect(
        "Cities",
        options=sorted(df["city"].unique().tolist()),
        default=[],
        help="Empty = all cities",
    )
    channels = st.multiselect(
        "Channel",
        options=sorted(df["channel"].unique().tolist()),
        default=[],
    )
    service_types = st.multiselect(
        "Service type",
        options=sorted(df["service_type"].unique().tolist()),
        default=[],
    )

# Apply filters
fdf = df.copy()
if cities:
    fdf = fdf[fdf["city"].isin(cities)]
if channels:
    fdf = fdf[fdf["channel"].isin(channels)]
if service_types:
    fdf = fdf[fdf["service_type"].isin(service_types)]

# ============================================================
# TOP BANNER
# ============================================================

st.markdown(f"""
    <div style="padding: 16px 0 8px 0;">
        <div style="font-size: 13px; color: {COLOR_MUTED}; letter-spacing: 2px; font-weight: 600; text-transform: uppercase;">Portfolio Demo · Marketplace Operations</div>
        <div style="font-size: 30px; font-weight: 700; color: {COLOR_INK}; margin-top: 4px;">Four operating patterns · transferable across industries</div>
        <div style="font-size: 14px; color: {COLOR_MUTED}; font-style: italic; margin-top: 8px; max-width: 900px;">
            Each tab demonstrates one operating principle through interactive analysis. The patterns transfer
            across marketplace operations, fleet management, key account management, and B2B platform supply.
            The dataset is fictional; the patterns and analytical discipline are not.
        </div>
    </div>
""", unsafe_allow_html=True)

active = []
if cities: active.append(f"{len(cities)} cit{'ies' if len(cities)>1 else 'y'}")
if channels: active.append(f"{len(channels)} channel{'s' if len(channels)>1 else ''}")
if service_types: active.append(f"{len(service_types)} service type{'s' if len(service_types)>1 else ''}")
scope_text = " · ".join(active) if active else "All cities · all channels · all service types"
st.markdown(f"<div style='font-size: 11px; color: {COLOR_MUTED}; letter-spacing: 1px; padding-top: 8px;'>SCOPE: {scope_text.upper()} · {len(fdf):,} records</div>", unsafe_allow_html=True)

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab_about = st.tabs([
    "1 · Diagnose before levering",
    "2 · Grow with discipline",
    "3 · Partner accountability",
    "4 · Quality economics",
    "About",
])

# ─────────────────────────────────────────────────────────────────
# TAB 1 — Diagnose before levering
# ─────────────────────────────────────────────────────────────────
with tab1:
    pattern_translation(
        principle="One aggregate metric can hide two distinct mechanisms. Decompose by structural feature before designing interventions.",
        domain_shown="Marketplace failure rate (services where the partner arrived but the transaction didn't complete)",
        transferable_to="Fleet downtime · Account churn · Defect rate · Logistics rejection · Any KPI built on outcome aggregates",
    )

    section_header("Headline metric", "What looks like one number")

    total = len(fdf)
    failures = int(fdf["is_failed"].sum())
    fail_rate = 100 * failures / total if total else 0
    completed = int(fdf["is_completed"].sum())
    rev_at_risk = float(fdf.loc[fdf["is_failed"], "service_value"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("FAILURE RATE", f"{fail_rate:.2f}%", f"{failures:,} of {total:,} services", color=COLOR_BAD)
    with c2:
        kpi_card("COMPLETED", f"{100*completed/total:.1f}%", f"{completed:,} services", color=COLOR_GOOD)
    with c3:
        kpi_card("REVENUE AT RISK", f"€{rev_at_risk:,.0f}", "Quarter · failed service value", color=COLOR_BAD)
    with c4:
        kpi_card("AVG SERVICE VALUE", f"€{fdf['service_value'].mean():.0f}", "Per service across all outcomes", color=COLOR_MUTED)

    section_header("The decomposition", "Same label, two different mechanisms")

    fail_subset = fdf[fdf["is_failed"]]
    if len(fail_subset) > 0:
        zero_km = int(fail_subset["is_zero_km"].sum())
        some_km = len(fail_subset) - zero_km

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"""
                <div style="padding: 14px 18px; background: #FEF3C7; border-left: 4px solid {COLOR_WARN}; border-radius: 4px;">
                    <div style="font-size: 11px; color: {COLOR_WARN}; letter-spacing: 1px; font-weight: 700;">MECHANISM A · ZERO-DISTANCE</div>
                    <div style="font-size: 28px; font-weight: 700; color: {COLOR_INK}; font-feature-settings: 'tnum';">{zero_km:,} <span style="color:{COLOR_MUTED}; font-size: 18px; font-weight: 400;">({100*zero_km/len(fail_subset):.0f}%)</span></div>
                    <div style="font-size: 12px; color: {COLOR_INK}; margin-top: 6px;">Partner arrived, customer never connected. <strong>Customer-side problem.</strong></div>
                    <div style="font-size: 11px; color: {COLOR_MUTED}; margin-top: 6px; font-style: italic;">Lever: pre-arrival comms, customer-finder, terminal coordination.</div>
                </div>
            """, unsafe_allow_html=True)
            st.write("")
            st.markdown(f"""
                <div style="padding: 14px 18px; background: {COLOR_PANEL}; border-left: 4px solid {COLOR_MUTED}; border-radius: 4px;">
                    <div style="font-size: 11px; color: {COLOR_MUTED}; letter-spacing: 1px; font-weight: 700;">MECHANISM B · SOME-DISTANCE</div>
                    <div style="font-size: 28px; font-weight: 700; color: {COLOR_INK}; font-feature-settings: 'tnum';">{some_km:,} <span style="color:{COLOR_MUTED}; font-size: 18px; font-weight: 400;">({100*some_km/len(fail_subset):.0f}%)</span></div>
                    <div style="font-size: 12px; color: {COLOR_INK}; margin-top: 6px;">Travel started but the service didn't complete. <strong>Qualitative investigation needed.</strong></div>
                    <div style="font-size: 11px; color: {COLOR_MUTED}; margin-top: 6px; font-style: italic;">Lever: structured interviews with partners running this pattern.</div>
                </div>
            """, unsafe_allow_html=True)

        with c2:
            # Failure rate by city, sorted
            city_fail = fdf.groupby("city").agg(total=("service_id", "size"), failed=("is_failed", "sum")).reset_index()
            city_fail["rate"] = 100 * city_fail["failed"] / city_fail["total"]
            city_fail = city_fail[city_fail["total"] >= 50].sort_values("rate", ascending=True)

            fig = go.Figure()
            colors_list = [COLOR_BAD if r > 8 else (COLOR_WARN if r > 5 else COLOR_GOOD) for r in city_fail["rate"]]
            fig.add_bar(
                y=city_fail["city"], x=city_fail["rate"], orientation="h",
                marker_color=colors_list,
                text=[f"{v:.1f}%" for v in city_fail["rate"]], textposition="outside",
                hovertemplate="<b>%{y}</b><br>Failure rate: %{x:.2f}%<br>Records: %{customdata:,}<extra></extra>",
                customdata=city_fail["total"],
            )
            fig.update_layout(
                title=dict(text="<b>Failure rate by city</b>", font=dict(size=14, color=COLOR_INK)),
                height=420, margin=dict(l=80, r=30, t=40, b=20),
                xaxis=dict(title="Failure rate (%)", showgrid=True, gridcolor=COLOR_PANEL_DARK),
                yaxis=dict(title=""),
                plot_bgcolor=COLOR_BG, paper_bgcolor=COLOR_BG,
                font=dict(family="system-ui, sans-serif", color=COLOR_INK),
            )
            st.plotly_chart(fig, use_container_width=True)

    section_header("Why this matters", "")
    st.markdown(f"""
        <div style="font-size: 14px; color: {COLOR_INK}; line-height: 1.6;">
            A single failure-rate KPI obscures two different operational events. Treating them as one problem means applying
            the wrong fix to half the cases — pre-arrival comms can't address a service that started but didn't finish, and
            structured interviews don't help with customer no-shows. <strong>The first analytical move is structural decomposition:
            find a field in the data that splits the aggregate into mechanisms, then design lever sets per mechanism.</strong>
            In this dataset the splitting field is distance; in fleet operations it's failure mode (mechanical vs. logistics);
            in account management it's churn cause (price vs. service); in defect analysis it's failure stage.
        </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# TAB 2 — Grow with discipline
# ─────────────────────────────────────────────────────────────────
with tab2:
    pattern_translation(
        principle="Markets earn growth investment by passing explicit gates. Filter-passing is necessary but not sufficient; supply depth is the second-layer test the gates don't catch.",
        domain_shown="City selection for marketplace expansion · which cities pass operational readiness, concentration, and supply-depth gates",
        transferable_to="Account expansion · New territory entry · Product launch in new region · Channel partner selection",
    )

    section_header("Filter gates", "Three numerical gates + one supply-depth qualitative gate")

    # Compute per-city gate performance
    city_stats = []
    for city in fdf["city"].unique():
        cd = fdf[fdf["city"] == city]
        if len(cd) < 50:
            continue

        # Readiness: completion rate
        completion = 100 * cd["is_completed"].mean()
        # Failure rate (proxy for rejection-equivalent)
        fail_rate = 100 * cd["is_failed"].mean()
        # Concentration: HHI by partner
        shares = cd.groupby("partner_id").size() / len(cd)
        hhi = (shares ** 2).sum()
        # Supply depth: unique partners + median services per partner
        n_partners = cd["partner_id"].nunique()
        median_per_partner = cd.groupby("partner_id").size().median()

        # Gate evaluation
        readiness_pass = completion >= 92
        concentration_pass = hhi < 0.18
        failure_pass = fail_rate < 8
        supply_depth_pass = n_partners >= 8 and median_per_partner >= 100

        gates_passed = sum([readiness_pass, concentration_pass, failure_pass, supply_depth_pass])

        # Verdict
        if gates_passed == 4:
            verdict = "Growth candidate"
            verdict_color = COLOR_GOOD
        elif gates_passed == 3 and not supply_depth_pass:
            verdict = "Deferred — supply depth"
            verdict_color = COLOR_WARN
        elif not failure_pass:
            verdict = "Remediation candidate"
            verdict_color = COLOR_BAD
        elif not concentration_pass:
            verdict = "Diversify supply first"
            verdict_color = COLOR_WARN
        else:
            verdict = "Hold · monitor"
            verdict_color = COLOR_MUTED

        city_stats.append({
            "City": city,
            "Records": len(cd),
            "Completion": completion,
            "Failure rate": fail_rate,
            "HHI": hhi,
            "Partners": n_partners,
            "Median svc/partner": median_per_partner,
            "Readiness gate": "✓" if readiness_pass else "✗",
            "Concentration gate": "✓" if concentration_pass else "✗",
            "Failure-rate gate": "✓" if failure_pass else "✗",
            "Supply-depth gate": "✓" if supply_depth_pass else "✗",
            "Verdict": verdict,
            "_verdict_color": verdict_color,
        })

    gate_df = pd.DataFrame(city_stats).sort_values("Failure rate", ascending=True)

    # Verdict summary
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        n_growth = (gate_df["Verdict"] == "Growth candidate").sum()
        kpi_card("GROWTH CANDIDATES", f"{n_growth}", "Pass all four gates", color=COLOR_GOOD)
    with c2:
        n_defer = gate_df["Verdict"].str.contains("Deferred").sum()
        kpi_card("DEFERRED", f"{n_defer}", "Pass on paper, supply too thin", color=COLOR_WARN)
    with c3:
        n_remediate = (gate_df["Verdict"] == "Remediation candidate").sum()
        kpi_card("REMEDIATION", f"{n_remediate}", "Failure rate above gate", color=COLOR_BAD)
    with c4:
        n_diversify = gate_df["Verdict"].str.contains("Diversify").sum()
        kpi_card("DIVERSIFY FIRST", f"{n_diversify}", "Supply too concentrated", color=COLOR_WARN)

    section_header("Per-city gate evaluation", "Numerical readiness on the left, supply-depth on the right, verdict at the end")

    # Display table
    display_df = gate_df[[
        "City", "Records", "Completion", "Failure rate", "HHI",
        "Partners", "Median svc/partner",
        "Readiness gate", "Concentration gate", "Failure-rate gate", "Supply-depth gate", "Verdict"
    ]].copy()

    st.dataframe(
        display_df.style.format({
            "Records": "{:,.0f}",
            "Completion": "{:.1f}%",
            "Failure rate": "{:.2f}%",
            "HHI": "{:.3f}",
            "Partners": "{:.0f}",
            "Median svc/partner": "{:.0f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    section_header("Why filter-passing isn't sufficient", "The deferred case")

    deferred = gate_df[gate_df["Verdict"].str.contains("Deferred")]
    if len(deferred) > 0:
        for _, row in deferred.iterrows():
            st.markdown(f"""
                <div style="padding: 14px 18px; background: #FEF3C7; border-left: 4px solid {COLOR_WARN}; border-radius: 4px; margin-bottom: 16px;">
                    <div style="font-size: 11px; color: {COLOR_WARN}; letter-spacing: 1px; font-weight: 700;">DEFERRED CASE · {row['City'].upper()}</div>
                    <div style="font-size: 16px; font-weight: 600; color: {COLOR_INK}; margin-top: 6px;">
                        Passes 3 of 4 gates — failure rate {row['Failure rate']:.2f}%, completion {row['Completion']:.1f}%, HHI {row['HHI']:.2f}.
                    </div>
                    <div style="font-size: 13px; color: {COLOR_INK}; margin-top: 8px; line-height: 1.5;">
                        But only <strong>{row['Partners']} partners</strong> with median <strong>{row['Median svc/partner']:.0f} services per partner</strong> — supply base too thin to absorb
                        growth pressure. The headline metrics look fine; the layer beneath them shows fragility. <strong>Decision:
                        defer to next half, onboard 2-3 additional partners first, then revisit.</strong>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown(f"""
        <div style="font-size: 14px; color: {COLOR_INK}; line-height: 1.6; margin-top: 16px;">
            <strong>The pattern:</strong> A market that passes filter gates on paper can still fail under growth pressure if the supply base
            beneath the gates is too fragile. Junior frameworks treat filter-passing as sufficient. Senior frameworks ask:
            <em>"can this supply structure absorb 2× volume without the metrics breaking?"</em>
            The deferral decision is the layer of judgment the gates don't encode.
        </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# TAB 3 — Partner accountability
# ─────────────────────────────────────────────────────────────────
with tab3:
    pattern_translation(
        principle="Tiered partner scoring turns performance data into a structured commercial conversation. Same data, framed for action.",
        domain_shown="Marketplace supply partners (LSPs) scored A/B/C/D by failure rate, each tier mapped to a specific commercial action",
        transferable_to="Fleet operator performance · Key account health · Supplier accountability · Channel partner reviews · Vendor scorecards",
    )

    section_header("Tier classification", "A = standard · B = monitor · C = improvement plan · D = deactivation review")

    # Build partner scorecard
    min_services = st.slider("Minimum services to score a partner", min_value=20, max_value=500, value=50, step=10)

    pdf_full = fdf.groupby("partner_id").agg(
        services=("service_id", "size"),
        failures=("is_failed", "sum"),
        revenue=("service_value", "sum"),
        payout=("partner_payout", "sum"),
        avg_value=("service_value", "mean"),
    ).reset_index()
    pdf_full["failure_rate"] = 100 * pdf_full["failures"] / pdf_full["services"]
    pdf_full["contribution"] = pdf_full["revenue"] - pdf_full["payout"]
    pdf_full["contribution_per_service"] = pdf_full["contribution"] / pdf_full["services"]
    pdf_full["volume_share"] = 100 * pdf_full["services"] / pdf_full["services"].sum()
    pdf_full["tier"] = pdf_full["failure_rate"].apply(assign_tier)
    pdf_full = pdf_full[pdf_full["services"] >= min_services].sort_values("services", ascending=False)

    # Tier summary
    c1, c2, c3, c4 = st.columns(4)
    for col, tier in zip([c1, c2, c3, c4], ["A", "B", "C", "D"]):
        n = (pdf_full["tier"] == tier).sum()
        vol_share = 100 * pdf_full.loc[pdf_full["tier"] == tier, "services"].sum() / pdf_full["services"].sum() if len(pdf_full) else 0
        labels = {
            "A": ("TIER A · STANDARD", "Preferred routing"),
            "B": ("TIER B · MONITOR", "Quarterly review"),
            "C": ("TIER C · IMPROVE", "90-day plan"),
            "D": ("TIER D · REVIEW", "Deactivation timeline"),
        }
        with col:
            kpi_card(labels[tier][0], f"{n}", f"{vol_share:.0f}% of volume · {labels[tier][1]}", color=TIER_COLORS[tier])

    section_header("Bubble view", "Volume share × failure rate · bubble = revenue at risk")

    pdf_view = pdf_full.copy()
    pdf_view["revenue_at_risk"] = pdf_view["failures"] * pdf_view["avg_value"]

    fig = px.scatter(
        pdf_view, x="volume_share", y="failure_rate", size="revenue_at_risk", color="tier",
        hover_name="partner_id",
        color_discrete_map=TIER_COLORS,
        category_orders={"tier": ["A", "B", "C", "D"]},
        size_max=44,
        labels={"volume_share": "Volume share (%)", "failure_rate": "Failure rate (%)", "tier": "Tier"},
    )
    fig.add_hline(y=TIER_THRESHOLDS["B"], line_dash="dot", line_color=COLOR_MUTED, opacity=0.4)
    fig.add_hline(y=TIER_THRESHOLDS["C"], line_dash="dot", line_color=COLOR_WARN, opacity=0.5)
    fig.add_hline(y=TIER_THRESHOLDS["D"], line_dash="dot", line_color=COLOR_BAD, opacity=0.6)
    fig.update_layout(
        height=440,
        plot_bgcolor=COLOR_BG, paper_bgcolor=COLOR_BG,
        font=dict(family="system-ui", color=COLOR_INK),
    )
    st.plotly_chart(fig, use_container_width=True)

    section_header("Scorecard table", "All partners side-by-side · click any column header to sort · color intensity scales with the metric")

    # Tier filter chips above the table
    tier_filter = st.multiselect(
        "Filter by tier",
        options=["A", "B", "C", "D"],
        default=["A", "B", "C", "D"],
        help="Filter the table to specific tiers — useful for focusing the partner conversation on Tier C/D",
    )

    table_df = pdf_full[pdf_full["tier"].isin(tier_filter)].copy()

    if len(table_df) == 0:
        st.info("No partners match the current tier filter.")
    else:
        # Summary bar above the table
        st.markdown(
            f"""
            <div style="font-size: 11px; color: {COLOR_MUTED}; letter-spacing: 1px; padding: 4px 0 12px 0;">
                SHOWING <strong style="color: {COLOR_INK};">{len(table_df):,}</strong> OF {len(pdf_full):,} PARTNERS ·
                {int(table_df['services'].sum()):,} SERVICES ·
                €{table_df['contribution'].sum():,.0f} CONTRIBUTION
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Build display dataframe — friendly column names
        display = table_df[[
            "partner_id", "tier", "services", "volume_share",
            "failure_rate", "contribution_per_service", "contribution", "avg_value",
        ]].rename(columns={
            "partner_id": "Partner",
            "tier": "Tier",
            "services": "Services",
            "volume_share": "Vol %",
            "failure_rate": "Failure %",
            "contribution_per_service": "€/service",
            "contribution": "Contribution",
            "avg_value": "Avg value",
        })

        # Color-graded styling — functional, scales with the metric being measured
        styled = (
            display.style
            .format({
                "Services": "{:,.0f}",
                "Vol %": "{:.1f}%",
                "Failure %": "{:.2f}%",
                "€/service": "€{:.2f}",
                "Contribution": "€{:,.0f}",
                "Avg value": "€{:.0f}",
            })
            .map(lambda v: value_gradient(v, 0, 25, "red"), subset=["Failure %"])
            .map(lambda v: value_gradient(v, 0, 50, "green"), subset=["€/service"])
            .map(lambda v: value_gradient(v, 0, table_df["volume_share"].max(), "blue"), subset=["Vol %"])
        )

        st.dataframe(
            styled,
            use_container_width=True,
            hide_index=True,
            height=min(600, 56 + len(table_df) * 35),
        )

        st.caption(
            "Color gradients: red intensity scales with failure rate · green with contribution per service · "
            "blue with volume share. Tier column shows the resulting classification."
        )

    section_header("Per-tier commercial action", "What each tier triggers in the partner conversation")

    actions = [
        ("A", "Preferred-routing partnership", "Standard contract terms · automatic volume share · annual review. The healthy core; protect by not over-managing."),
        ("B", "Quarterly business review", "Monitor for trend deterioration · share peer benchmarks · light intervention only if trend reverses."),
        ("C", "90-day structured improvement plan", "Named targets · weekly metric review · joint action plan owned by partner + ops lead. If no movement in 90 days, escalate to D."),
        ("D", "Deactivation timeline", "Formal notice · 60-day improvement window · contingency supply lined up · removal if metrics don't move. Volume reroutes to higher tiers."),
    ]

    for tier, action, detail in actions:
        st.markdown(f"""
            <div style="padding: 14px 18px; background: {COLOR_BG}; border: 1px solid {COLOR_PANEL_DARK};
                        border-left: 4px solid {TIER_COLORS[tier]}; border-radius: 4px; margin-bottom: 10px;">
                <div style="display: flex; align-items: center; gap: 12px;">
                    <div style="background: {TIER_COLORS[tier]}; color: white; font-weight: 700; padding: 4px 10px;
                                border-radius: 3px; font-size: 13px;">TIER {tier}</div>
                    <div style="font-weight: 700; color: {COLOR_INK}; font-size: 15px;">{action}</div>
                </div>
                <div style="color: {COLOR_INK}; font-size: 13px; margin-top: 8px; line-height: 1.5;">{detail}</div>
            </div>
        """, unsafe_allow_html=True)

    section_header("Per-partner drill-down", "Pick any partner to see their detailed scorecard")

    selected = st.selectbox("Select partner", options=pdf_full["partner_id"].tolist())
    if selected:
        prow = pdf_full[pdf_full["partner_id"] == selected].iloc[0]
        partner_rides = fdf[fdf["partner_id"] == selected]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""
                <div style="background: {COLOR_BG}; border: 1px solid {COLOR_PANEL_DARK};
                            border-left: 4px solid {TIER_COLORS.get(prow['tier'], COLOR_MUTED)};
                            padding: 14px 18px; border-radius: 4px;">
                    <div style="color: {COLOR_MUTED}; font-size: 11px; font-weight: 600; letter-spacing: 1px; text-transform: uppercase;">{selected[:30]}</div>
                    <div style="margin-top: 10px;">{tier_pill(prow['tier'])}</div>
                    <div style="color: {COLOR_MUTED}; font-size: 12px; margin-top: 8px;">{int(prow['services']):,} services · {prow['volume_share']:.1f}% of platform</div>
                </div>
            """, unsafe_allow_html=True)
        with c2:
            kpi_card("FAILURE RATE", f"{prow['failure_rate']:.2f}%", f"{int(prow['failures']):,} events", color=COLOR_BAD if prow['failure_rate'] > 3 else COLOR_WARN)
        with c3:
            kpi_card("€/SERVICE", f"€{prow['contribution_per_service']:.2f}", "Avg contribution")
        with c4:
            kpi_card("REVENUE", f"€{prow['revenue']:,.0f}", "Q1 total")

        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            city_dist = partner_rides.groupby("city").size().reset_index(name="services").sort_values("services", ascending=True).tail(10)
            fig = go.Figure()
            fig.add_bar(
                y=city_dist["city"], x=city_dist["services"], orientation="h",
                marker_color=COLOR_INK,
                text=[f"{v:,}" for v in city_dist["services"]], textposition="outside",
            )
            fig.update_layout(
                title="<b>Volume by city</b>", height=300,
                margin=dict(l=80, r=30, t=40, b=20),
                plot_bgcolor=COLOR_BG, paper_bgcolor=COLOR_BG,
                font=dict(family="system-ui", color=COLOR_INK),
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            channel_dist = partner_rides.groupby("channel").size().reset_index(name="services")
            fig = px.pie(channel_dist, values="services", names="channel",
                         color_discrete_sequence=[COLOR_INK, COLOR_GOOD], hole=0.5)
            fig.update_traces(textposition="outside", textinfo="label+percent")
            fig.update_layout(title="<b>Channel mix</b>", height=300,
                              margin=dict(l=20, r=20, t=40, b=20),
                              plot_bgcolor=COLOR_BG, paper_bgcolor=COLOR_BG,
                              font=dict(family="system-ui", color=COLOR_INK),
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────
# TAB 4 — Quality economics
# ─────────────────────────────────────────────────────────────────
with tab4:
    pattern_translation(
        principle="Quality failures cost money. Translating quality into a per-unit P&L number prevents quality-vs-margin trade-offs from drifting silently during scale-up.",
        domain_shown="Per-service contribution (gross revenue − partner payout) adjusted for quality penalties (failures, late arrivals, low ratings)",
        transferable_to="Per-account contribution · Per-vehicle profitability · Per-route economics · Any unit-economics metric where quality should reduce reported contribution",
    )

    section_header("The formula", "Quality Contribution Index per service")

    st.markdown(f"""
        <div style="background: {COLOR_PANEL}; border-left: 4px solid {COLOR_GOOD};
                    padding: 14px 18px; border-radius: 3px; font-size: 14px; color: {COLOR_INK};">
            <strong>QCI = (Service value − Partner payout − Quality penalties) ÷ services</strong><br>
            <span style="font-size: 13px; color: {COLOR_MUTED}; font-style: italic;">
            Gross contribution minus three quality penalties: failures, late arrivals, low ratings.
            Penalty values are configurable below — sanity-check the sensitivity.
            </span>
        </div>
    """, unsafe_allow_html=True)

    n_total = len(fdf)
    gross_revenue = float(fdf["service_value"].sum())
    total_payout = float(fdf["partner_payout"].sum())
    gross_contribution = gross_revenue - total_payout
    gross_per_service = gross_contribution / n_total if n_total else 0

    section_header("Gross contribution baseline", "Before any quality penalties")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("GROSS REVENUE", f"€{gross_revenue:,.0f}", f"{n_total:,} services")
    with c2:
        kpi_card("PARTNER PAYOUT", f"€{total_payout:,.0f}", "Paid to supply partners")
    with c3:
        kpi_card("GROSS CONTRIBUTION", f"€{gross_contribution:,.0f}", "Revenue minus payout")
    with c4:
        kpi_card("GROSS / SERVICE", f"€{gross_per_service:.2f}", "Baseline before penalties", color=COLOR_GOOD)

    section_header("Penalty calculator", "Three penalty types · sliders configure the assumed cost per event")

    st.caption("Penalty values are calibrated approximations. In a real engagement, refund and complaint data turn these into measured costs.")

    # Penalty 1: failures
    fail_subset = fdf[fdf["is_failed"]]
    n_fail = len(fail_subset)
    fail_rev = float(fail_subset["service_value"].sum())

    pc1, pc2 = st.columns([1, 2])
    with pc1:
        st.markdown(f"""
            <div style="background: {COLOR_BG}; border: 1px solid {COLOR_PANEL_DARK};
                        border-left: 4px solid {COLOR_BAD}; padding: 14px 16px; border-radius: 4px;">
                <div style="font-size: 11px; color: {COLOR_BAD}; letter-spacing: 1px; font-weight: 700;">PENALTY 1 · FAILURE EVENT</div>
                <div style="font-size: 14px; font-weight: 600; color: {COLOR_INK}; margin-top: 6px;">Service did not complete</div>
                <div style="font-size: 11px; color: {COLOR_MUTED}; margin-top: 4px;">Revenue not collected, brand damage, customer LTV impact.</div>
            </div>
        """, unsafe_allow_html=True)
    with pc2:
        st.markdown(f"**Events:** {n_fail:,} · **Revenue not collected:** €{fail_rev:,.0f}")
        st.caption("Severity multiplier × revenue at risk. 1.0 = revenue-at-risk only; >1.0 weights brand damage.")
        sev_mult = st.slider("Failure severity multiplier", 0.5, 3.0, 1.0, 0.1, key="sev")
    fail_penalty_total = fail_rev * sev_mult
    fail_per_service = fail_penalty_total / n_total if n_total else 0

    # Penalty 2: late arrivals
    n_late = int(fdf["is_late"].sum())
    pc1, pc2 = st.columns([1, 2])
    with pc1:
        st.markdown(f"""
            <div style="background: {COLOR_BG}; border: 1px solid {COLOR_PANEL_DARK};
                        border-left: 4px solid {COLOR_WARN}; padding: 14px 16px; border-radius: 4px;">
                <div style="font-size: 11px; color: {COLOR_WARN}; letter-spacing: 1px; font-weight: 700;">PENALTY 2 · LATE ARRIVAL</div>
                <div style="font-size: 14px; font-weight: 600; color: {COLOR_INK}; margin-top: 6px;">Arrived &gt; 15 min late</div>
                <div style="font-size: 11px; color: {COLOR_MUTED}; margin-top: 4px;">Reliability breach. Customer felt it; brand cost real but bounded.</div>
            </div>
        """, unsafe_allow_html=True)
    with pc2:
        st.markdown(f"**Events:** {n_late:,} services arrived more than 15 min late")
        late_cost = st.slider("Cost per late event (€)", 0, 50, 10, 5, key="late")
    late_penalty_total = n_late * late_cost
    late_per_service = late_penalty_total / n_total if n_total else 0

    # Penalty 3: low ratings
    n_low_rated = int(fdf["low_rating"].sum())
    pc1, pc2 = st.columns([1, 2])
    with pc1:
        st.markdown(f"""
            <div style="background: {COLOR_BG}; border: 1px solid {COLOR_PANEL_DARK};
                        border-left: 4px solid {COLOR_INK}; padding: 14px 16px; border-radius: 4px;">
                <div style="font-size: 11px; color: {COLOR_INK}; letter-spacing: 1px; font-weight: 700;">PENALTY 3 · LOW RATING</div>
                <div style="font-size: 14px; font-weight: 600; color: {COLOR_INK}; margin-top: 6px;">Rated &lt; 5 stars</div>
                <div style="font-size: 11px; color: {COLOR_MUTED}; margin-top: 4px;">Customer-reported quality failure (rating coverage caveat applies).</div>
            </div>
        """, unsafe_allow_html=True)
    with pc2:
        st.markdown(f"**Events:** {n_low_rated:,} services rated below 5")
        low_cost = st.slider("Cost per low-rating event (€)", 0, 100, 25, 5, key="low")
    low_penalty_total = n_low_rated * low_cost
    low_per_service = low_penalty_total / n_total if n_total else 0

    # Penalised QCI
    section_header("QCI per service · gross minus penalties", "")

    total_penalty = fail_penalty_total + late_penalty_total + low_penalty_total
    penalty_per_service = total_penalty / n_total if n_total else 0
    qci = gross_per_service - penalty_per_service

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("GROSS / SERVICE", f"€{gross_per_service:.2f}", "Before penalties", color=COLOR_GOOD)
    with c2:
        kpi_card("PENALTY DRAG", f"€{penalty_per_service:.2f}", f"€{total_penalty:,.0f} total", color=COLOR_BAD)
    with c3:
        kpi_card("QCI / SERVICE", f"€{qci:.2f}", "After all penalties", color=COLOR_WARN)
    with c4:
        target = gross_per_service * 1.08
        kpi_card("+8% TARGET", f"€{target:.2f}", "Goal · raise gross baseline", color=COLOR_GOOD)

    # Waterfall
    section_header("Waterfall", "From gross revenue to QCI per service")

    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=["absolute", "relative", "total", "relative", "relative", "relative", "total"],
        x=["Gross revenue<br>per service", "− Partner payout", "Gross contribution",
           "− Failure penalty", "− Late penalty", "− Low-rating penalty", "QCI<br>per service"],
        y=[gross_revenue/n_total, -total_payout/n_total, None,
           -fail_per_service, -late_per_service, -low_per_service, None],
        text=[
            f"€{gross_revenue/n_total:.2f}", f"−€{total_payout/n_total:.2f}", f"€{gross_per_service:.2f}",
            f"−€{fail_per_service:.2f}", f"−€{late_per_service:.2f}", f"−€{low_per_service:.2f}", f"€{qci:.2f}",
        ],
        textposition="outside",
        connector={"line": {"color": COLOR_MUTED}},
        increasing={"marker": {"color": COLOR_GOOD}},
        decreasing={"marker": {"color": COLOR_BAD}},
        totals={"marker": {"color": COLOR_INK}},
    ))
    fig.update_layout(
        height=420, margin=dict(l=40, r=20, t=20, b=80),
        yaxis=dict(title="€ per service", showgrid=True, gridcolor=COLOR_PANEL_DARK),
        plot_bgcolor=COLOR_BG, paper_bgcolor=COLOR_BG,
        font=dict(family="system-ui", color=COLOR_INK, size=11),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    section_header("Why this matters", "")
    st.markdown(f"""
        <div style="font-size: 14px; color: {COLOR_INK}; line-height: 1.6;">
            Gross contribution treats every completed service as equally valuable. <strong>QCI doesn't.</strong>
            A service that finished but arrived late, ended with a low rating, or worse — failed entirely — still appears
            in the revenue line. The penalty layer pulls reported contribution down to reflect what the operation actually
            delivered. This becomes the bridge between operations and finance: scaling volume that lifts gross but drops
            QCI is hidden margin erosion. The sliders let you sanity-check what assumed penalty values produce — in a real
            engagement, refund and complaint data make these measured numbers, not approximations.
        </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# ABOUT TAB
# ─────────────────────────────────────────────────────────────────
with tab_about:
    st.markdown(f"""
        <div style="font-size: 18px; color: {COLOR_INK}; line-height: 1.7; max-width: 820px;">
            <h2 style="color: {COLOR_INK};">About this dashboard</h2>
            <p>
                A portfolio demonstration of four operating principles I apply when leading marketplace operations.
                Built on synthetic data (MarketCo, a fictional European marketplace with 11 cities, 80 supply partners,
                and 25,000 services in Q1 2025) so the work can live publicly without confidentiality concerns.
            </p>
            <h3 style="color: {COLOR_INK}; margin-top: 32px;">Why these four tabs</h3>
            <p>
                Each tab demonstrates one principle deeply enough to explain in a 2-3 minute interview conversation.
                Together they cover the analytical → strategic → operational arc that distinguishes senior marketplace
                operations work: diagnose carefully, grow with discipline, structure partner accountability, translate
                quality into economics.
            </p>
            <h3 style="color: {COLOR_INK}; margin-top: 32px;">The transferability framing</h3>
            <p>
                Every tab carries a "pattern translation" strip at the top — explicitly naming what's shown,
                what principle it demonstrates, and what other industries it transfers to. The same tier-classification
                logic works for fleet operators, key accounts, suppliers, or channel partners. The same gate-based market
                selection works for territory expansion, account expansion, or product launches. <strong>The pattern is
                the contribution; the industry vocabulary is interchangeable.</strong>
            </p>
            <h3 style="color: {COLOR_INK}; margin-top: 32px;">What's not in this demo</h3>
            <p>
                Real client data, identifiable customer information, proprietary frameworks belonging to past employers.
                The dataset is generated; the patterns are based on operational disciplines I've applied across mobility
                marketplaces (Wolt, Bolt, Bliq) and fleet SaaS (Nexio Fleet via Salas UG).
            </p>
            <h3 style="color: {COLOR_INK}; margin-top: 32px;">Stack</h3>
            <p>
                Python · pandas · Streamlit · Plotly. Synthetic data generated with numpy.
                Deployed on Streamlit Community Cloud.
            </p>
            <h3 style="color: {COLOR_INK}; margin-top: 32px;">Get in touch</h3>
            <p>
                <a href="https://portfolio.j-l-aguilar-salas.workers.dev/" target="_blank">Portfolio</a> ·
                <a href="https://www.linkedin.com/in/jorge-aguilar-ops/" target="_blank">LinkedIn</a> ·
                <a href="mailto:aguilarjorge@outlook.com">aguilarjorge@outlook.com</a>
            </p>
        </div>
    """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown(f"""
    <div style="color: {COLOR_MUTED}; font-size: 11px; padding: 12px 0; text-align: center;">
        Marketplace Operations Demo Dashboard ·
        Built by Jorge Aguilar ·
        <a href="https://portfolio.j-l-aguilar-salas.workers.dev/" target="_blank" style="color: {COLOR_MUTED};">Portfolio</a> ·
        Synthetic data · 25,000 records · Q1 2025
    </div>
""", unsafe_allow_html=True)
