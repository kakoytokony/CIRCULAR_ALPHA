"""Circular Alpha v2 — Quantitative Investment Management (KBTU Business School).

Multi-tab Streamlit product combining:
1. Network & Circularity Explorer (reused & expanded from Assignment 1)
2. Collapse Contagion Stress-Test Simulator (DebtRank + Balance-Sheet Channels + News Sentiment)
3. Cluster Lens (K-Means risk map w/ 200-copy noise check + Ward residual correlation clustering)
4. Rule Lab & Evidence Pack (GA2: Lagged SMA Trend Filter vs Buy-and-Hold, E1-E8, Canary check)
5. Daily AI News & Sentiment Agent (Scheduled 10:00 Asia/Almaty with 3-tier credibility filter)

Presentation only lives here: every user-facing string comes from
``locales/strings.json`` through ``t(...)`` and every colour from
``src/ui/palette.py``. Models and formulas live in ``core.py`` and ``src/``.
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.i18n import Translator
from src.mascot import mascot_mood, render_mascot, render_status_monitor
from src.ui.charts import cached_figure, show_chart
from src.ui.layout import (
    badge,
    callout,
    init_language,
    inject_theme,
    legend,
    status_bar,
    table,
    window,
)
from src.ui.palette import (
    COLORS,
    DIVERGING_SCALE,
    EDGE_COLORS,
    EDGE_FALLBACK,
    NODE_COLORS,
    SEQUENTIAL_SCALE,
    SERIES,
    hex_to_rgba,
)

lang = init_language()
t = Translator(lang)

st.set_page_config(
    page_title=t("app.page_title"),
    page_icon=str(Path(__file__).resolve().parent / "assets" / "mascot.png"),
    layout="wide",
)
inject_theme()

from core import (
    arc_midpoint,
    calculate_cycle_metrics,
    curved_arc_points,
    describe_cycle_amounts,
    format_money,
    prepare_relationships,
    validate_data,
)
from data import (
    BASE_DIR,
    load_companies,
    load_dictionary,
    load_financials,
    load_relationships,
)
from src.backtest import (
    build_equal_weight_basket,
    cost_sensitivity_and_breakeven,
    downside_risk_summary,
    paired_block_bootstrap_sharpe_diff,
    parameter_neighbors_check,
    run_canary_lookahead_test,
    run_rule_backtest,
    subperiod_and_startdate_check,
    summarize_strategy,
)
from src.clustering import (
    adjusted_rand_index,
    build_risk_features,
    evaluate_k_with_null_band,
    hierarchical_residual_clustering,
    kmeans_multistart,
    oos_cluster_portfolio_comparison,
    standardize_features,
)
from src.contagion import RECENT_IPO_LABEL, run_contagion_stress_test
from src.v3_tabs import render_analog_tab, render_bubble_tab, render_domino_tab
from src.live_data import load_prices_with_live_option
from src.news_agent import (
    get_company_sentiment_map,
    load_news_feed,
    run_daily_update,
)


# These four analyses are deterministic and expensive; keep their results across
# Streamlit reruns so tab switches do not recompute the quantitative evidence.
_evaluate_k_with_null_band = evaluate_k_with_null_band
_paired_block_bootstrap_sharpe_diff = paired_block_bootstrap_sharpe_diff
_hierarchical_residual_clustering = hierarchical_residual_clustering
_oos_cluster_portfolio_comparison = oos_cluster_portfolio_comparison


@st.cache_data(show_spinner=False)
def evaluate_k_with_null_band(*args, **kwargs):
    return _evaluate_k_with_null_band(*args, **kwargs)


@st.cache_data(show_spinner=False)
def paired_block_bootstrap_sharpe_diff(*args, **kwargs):
    return _paired_block_bootstrap_sharpe_diff(*args, **kwargs)


@st.cache_data(show_spinner=False)
def hierarchical_residual_clustering(*args, **kwargs):
    return _hierarchical_residual_clustering(*args, **kwargs)


@st.cache_data(show_spinner=False)
def oos_cluster_portfolio_comparison(*args, **kwargs):
    return _oos_cluster_portfolio_comparison(*args, **kwargs)


# Rerun speed: the same pure functions, memoised on their (hashable) inputs. Results are
# returned unchanged; a slider move only recomputes what actually depends on it.
_describe_cycle_amounts = describe_cycle_amounts
_run_contagion_stress_test = run_contagion_stress_test
_build_risk_features = build_risk_features
_kmeans_multistart = kmeans_multistart
_build_equal_weight_basket = build_equal_weight_basket
_run_canary_lookahead_test = run_canary_lookahead_test
_run_rule_backtest = run_rule_backtest
_cost_sensitivity_and_breakeven = cost_sensitivity_and_breakeven
_subperiod_and_startdate_check = subperiod_and_startdate_check
_parameter_neighbors_check = parameter_neighbors_check


@st.cache_data(show_spinner=False, max_entries=16)
def describe_cycle_amounts(*args, **kwargs):
    return _describe_cycle_amounts(*args, **kwargs)


# The price table is large; instead of re-hashing it on every call, these wrappers key
# on ``prices_token`` (source mode + snapshot version / live fetch time) and receive
# the table itself as ``_prices``, which st.cache_data does not hash.
@st.cache_data(show_spinner=False, max_entries=64)
def run_contagion_stress_test(*, prices_token: str, _prices, **kwargs):
    return _run_contagion_stress_test(prices=_prices, **kwargs)


@st.cache_data(show_spinner=False, max_entries=16)
def build_risk_features(prices_token: str, _prices, **kwargs):
    return _build_risk_features(_prices, **kwargs)


@st.cache_data(show_spinner=False, max_entries=32)
def kmeans_multistart(*args, **kwargs):
    return _kmeans_multistart(*args, **kwargs)


@st.cache_data(show_spinner=False, max_entries=8)
def build_equal_weight_basket(prices_token: str, _prices, tickers):
    return _build_equal_weight_basket(_prices, tickers)


@st.cache_data(show_spinner=False, max_entries=8)
def run_canary_lookahead_test(*args, **kwargs):
    return _run_canary_lookahead_test(*args, **kwargs)


@st.cache_data(show_spinner=False, max_entries=64)
def run_rule_backtest(*args, **kwargs):
    return _run_rule_backtest(*args, **kwargs)


@st.cache_data(show_spinner=False, max_entries=64)
def cost_sensitivity_and_breakeven(*args, **kwargs):
    return _cost_sensitivity_and_breakeven(*args, **kwargs)


@st.cache_data(show_spinner=False, max_entries=64)
def subperiod_and_startdate_check(*args, **kwargs):
    return _subperiod_and_startdate_check(*args, **kwargs)


@st.cache_data(show_spinner=False, max_entries=64)
def parameter_neighbors_check(*args, **kwargs):
    return _parameter_neighbors_check(*args, **kwargs)


def _price_snapshot_version() -> float:
    """Newest mtime of the offline CSV snapshot: a daily data refresh invalidates the cache."""
    raw = BASE_DIR / "data" / "raw"
    return max((p.stat().st_mtime for p in raw.glob("*.csv")), default=0.0)


@st.cache_data(show_spinner=False, max_entries=4)
def _offline_prices(snapshot_version: float):
    return load_prices_with_live_option(live_mode=False)


@st.cache_data(show_spinner=False, ttl=900, max_entries=1)
def _live_prices():
    return load_prices_with_live_option(live_mode=True)


def load_prices(live_mode: bool):
    """Cache key depends on the data-source mode: live (15-minute TTL) vs offline snapshot."""
    return _live_prices() if live_mode else _offline_prices(_price_snapshot_version())


_DATE_RANGE = re.compile(r"(\d{4}-\d{2}-\d{2}) to (\d{4}-\d{2}-\d{2})")


def date_range(text: str) -> str:
    return _DATE_RANGE.sub(r"\1 – \2", str(text))


def localized_table(df: pd.DataFrame, domain: str, *, value_domains: dict[str, str] | None = None, max_height: int | None = None) -> None:
    """Display copy of a model table: localized headers and category labels, same numbers."""
    shown = df.copy()
    for column in shown.columns:  # "2023-01-04 to 2024-12-31" -> "2023-01-04 – 2024-12-31"
        if shown[column].dtype == object:
            shown[column] = shown[column].map(lambda v: _DATE_RANGE.sub(r"\1 – \2", v) if isinstance(v, str) else v)
    for column, value_domain in (value_domains or {}).items():
        if column in shown.columns:
            shown[column] = shown[column].map(lambda v, d=value_domain: t.value(d, v))
    table(t.columns(shown, domain), max_height=max_height)


def localize_subperiod(raw: str) -> str:
    """E4 row labels such as 'Start 2024-01-01' or 'Subperiod 2023-2024'."""
    if m := re.match(r"Start (.+)$", str(raw)):
        return t("value.e4.start", date=m.group(1))
    if m := re.match(r"Subperiod (.+)$", str(raw)):
        return t("value.e4.subperiod", window=m.group(1))
    return t.value("e4", raw)


@cached_figure()
def network_figure(net_df: pd.DataFrame, selected_name: str, hop_by_name: dict, lang_code: str):
    """Contagion network (same layout and styling); memoised because it does not
    depend on the shock size, only on the company, the link filter and the hop map."""
    tt = Translator(lang_code)
    graph = nx.DiGraph()
    graph.add_edges_from((str(r.source_company), str(r.target_company)) for r in net_df.itertuples())
    pos = nx.spring_layout(graph, seed=42, k=2.4, iterations=120)
    fig_net, annotations, pair_cnt = go.Figure(), [], {}
    for _, row in net_df.iterrows():
        s, tgt = str(row.source_company), str(row.target_company)
        if s not in pos or tgt not in pos:
            continue
        rep = pair_cnt.get((s, tgt), 0); pair_cnt[(s, tgt)] = rep + 1
        points = curved_arc_points(*pos[s], *pos[tgt], rep)
        connected = selected_name in (s, tgt) or hop_by_name.get(s, 99) <= 1 or hop_by_name.get(tgt, 99) <= 1
        color = EDGE_COLORS.get(str(row.relationship_type).lower(), EDGE_FALLBACK)
        dash = "solid" if str(row.evidence_status).lower() == "confirmed" else "dot"
        fig_net.add_trace(go.Scatter(x=[p[0] for p in points], y=[p[1] for p in points], mode="lines", line=dict(color=color, width=2.8 if connected else 1.2, dash=dash), opacity=1.0 if connected else 0.18, hoverinfo="skip", showlegend=False))
        mid = len(points) // 2; p0, p1 = points[max(0, mid - 1)], points[mid]
        mx, my = arc_midpoint(*pos[s], *pos[tgt], rep)
        amount = format_money(row.amount) if pd.notna(row.amount) else tt("common.not_disclosed")
        hover = tt(
            "contagion.network.hover_edge",
            source=html.escape(s), target=html.escape(tgt),
            relationship=html.escape(tt.value("rel", row.relationship_type)),
            amount=html.escape(str(amount)),
            evidence=html.escape(tt.value("evidence", row.evidence_status)),
            source_title=html.escape(str(row.source_title)),
        )
        fig_net.add_trace(go.Scatter(x=[mx], y=[my], mode="markers", marker=dict(size=14, color="rgba(0,0,0,0.01)"), customdata=[hover], hovertemplate="%{customdata}<extra></extra>", showlegend=False))
        annotations.append(dict(x=p1[0], y=p1[1], ax=p0[0], ay=p0[1], xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1.4, standoff=14, arrowcolor=color, opacity=1.0 if connected else 0.2))
    names = list(graph.nodes())
    colors, sizes = [], []
    for name in names:
        hop = hop_by_name.get(name, 99)
        if name == selected_name: colors.append(NODE_COLORS["selected"]); sizes.append(36)
        elif hop == 1: colors.append(NODE_COLORS["hop1"]); sizes.append(26)
        elif hop == 2: colors.append(NODE_COLORS["hop2"]); sizes.append(20)
        else: colors.append(NODE_COLORS["other"]); sizes.append(15)
    node_hover = [
        tt("contagion.network.hover_node", name=html.escape(n), hop=hop_by_name.get(n, tt("common.unconnected")))
        for n in names
    ]
    fig_net.add_trace(go.Scatter(x=[pos[n][0] for n in names], y=[pos[n][1] for n in names], mode="markers+text", text=names, textposition="top center", textfont=dict(size=11, color=COLORS["ink"]), marker=dict(size=sizes, color=colors, line=dict(width=1.5, color=COLORS["rule-strong"])), hovertext=node_hover, hovertemplate="%{hovertext}<extra></extra>", showlegend=False))
    fig_net.update_layout(height=620, xaxis=dict(visible=False), yaxis=dict(visible=False), margin=dict(l=35, r=35, t=20, b=20), annotations=annotations)
    return fig_net


def ticker_label(ticker: str) -> str:
    """Display label for rows without a ticker (the data values stay in English)."""
    if ticker == RECENT_IPO_LABEL:
        return t("contagion.ticker.recent_ipo")
    if ticker == "Private":
        return t("contagion.ticker.private")
    return str(ticker)


# --- Sidebar: data source + honest-result notice -------------------------------------
with st.sidebar:
    with window("side", t("side.title")):
        live_mode = st.toggle(
            t("side.live_toggle"),
            value=False,
            key="ctl_live",
            help=t("side.live_help"),
        )
        callout("side-notice", t("side.notice"), kind="assume", label=t("badge.notice"))
    monitor_slot = st.container()  # Alpha-chan Monitor, filled once the scenario is computed
    # Scenario-specific evidence and sentiment controls live in the hero tab.
    confirmed_only_global = False
    include_unverified_news = False

# --- Load Data ---
companies = load_companies()
relationships = load_relationships()
financials = load_financials()
dictionary = load_dictionary()
prices, price_status = load_prices(live_mode)
prices_token = f"{'live' if live_mode else 'offline'}|{price_status}|{_price_snapshot_version()}"
news_feed = load_news_feed()
sentiment_map = get_company_sentiment_map(news_feed, include_unverified=include_unverified_news)
validation = validate_data(companies, relationships)

status_bar(t, price_status=price_status, news_run=news_feed.get("last_run_almaty", "N/A"))

# --- Banner window: title, 30-second story, KPI row ---------------------------------
cycle_table_top, cycle_summary_top = calculate_cycle_metrics(
    companies, relationships, confirmed_only=confirmed_only_global
)
with window("banner", t("app.window_title"), strong=True):
    st.title(t("app.title"), anchor=False)
    callout("story", t("app.story"), kind="note", label=t("badge.story"))
    st.html(
        '<section class="ca-audience">'
        f'<h3 class="ca-audience__title">{html.escape(t("app.audience.title"))}</h3>'
        '<div class="ca-audience__grid">'
        + "".join(
            f'<p class="ca-audience__card"><span class="ca-audience__who">{html.escape(t(f"app.audience.{who}.who"))}</span>'
            f'<span class="ca-audience__pain">{html.escape(t(f"app.audience.{who}.pain"))}</span></p>'
            for who in ("investor", "risk", "research")
        )
        + "</div></section>"
    )
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(t("kpi.entities"), f"{validation['company_rows']}")
    k2.metric(t("kpi.links"), f"{validation['relationship_rows']}")
    k3.metric(t("kpi.loops"), f"{cycle_summary_top['cycle_count']}")
    k4.metric(t("kpi.verified_news"), f"{sum(1 for x in news_feed.get('items', []) if x.get('include_in_base_forecast'))}")

tab_contagion, tab_cluster, tab_news, tab_bubble, tab_domino, tab_analog, tab_rule = st.tabs([
    t("tab.contagion"),
    t("tab.cluster"),
    t("tab.news"),
    t("tab.bubble"),
    t("tab.domino"),
    t("tab.analog"),
    t("tab.rule"),
])

# ===========================================================================
# TAB 1: COLLAPSE CONTAGION SIMULATOR
# ===========================================================================
with tab_contagion:
    comp_names = companies["company_name"].astype(str).tolist()
    default_idx = comp_names.index("Anthropic PBC") if "Anthropic PBC" in comp_names else 0

    with window("contagion-setup", t("contagion.title")):
        st.markdown(t("contagion.intro"))
        callout("contagion-inputs", t("contagion.assumptions"), kind="assume", label=t("badge.assumption"))
        c_sel, c_sev, c_damp = st.columns([2, 1, 1])
        with c_sel:
            selected_name = st.selectbox(t("contagion.company"), comp_names, index=default_idx, key="ctl_company")
        with c_sev:
            shock_pct = st.slider(t("contagion.shock"), min_value=25, max_value=100, value=100, step=5, key="ctl_shock")
        with c_damp:
            damping = st.slider(t("contagion.damping"), min_value=0.15, max_value=0.60, value=0.35, step=0.05, key="ctl_damping")

        c_filter, c_sent = st.columns([2.3, 1.5])
        with c_filter:
            evidence_filter = st.radio(
                t("contagion.filter"),
                ["primary", "tier1"],
                index=1,
                format_func=lambda option: t(f"contagion.filter.{option}"),
                key="ctl_evidence",
            )
        with c_sent:
            apply_news = st.toggle(t("contagion.apply_news"), value=True, key="ctl_news")
    confirmed_only_scenario = evidence_filter == "primary"
    sentiment_for_run = sentiment_map if apply_news else {}
    cid_map = dict(zip(companies["company_name"].astype(str), companies["company_id"].astype(str)))
    failed_cid = cid_map[selected_name]

    impact_df, impact_summary = run_contagion_stress_test(
        companies=companies,
        relationships=relationships,
        financials=financials,
        failed_company_id=failed_cid,
        prices_token=prices_token,
        _prices=prices,
        shock_severity=shock_pct / 100.0,
        damping=damping,
        confirmed_only=confirmed_only_scenario,
        news_sentiment_by_company=sentiment_for_run,
    )

    net_df = prepare_relationships(companies, relationships, confirmed_only=confirmed_only_scenario).dropna(subset=["source_company", "target_company"])
    with window("contagion-network", t("contagion.network.title")):
        legend(t("legend.nodes"), [
            ("selected", t("legend.node.selected")),
            ("hop1", t("legend.node.hop1")),
            ("hop2", t("legend.node.hop2")),
            ("other", t("legend.node.other")),
        ])
        legend(t("legend.edges"), [
            ("equity", t("legend.edge.equity")),
            ("contract", t("legend.edge.contract")),
            ("guarantee", t("legend.edge.guarantee")),
            ("financing", t("legend.edge.financing")),
            ("neutral", t("legend.edge.confirmed")),
            ("neutral dotted", t("legend.edge.provisional")),
        ], lines=True)
        if not net_df.empty:
            hop_by_name = {selected_name: 0}
            if not impact_df.empty:
                hop_by_name.update({str(k): int(v) for k, v in zip(impact_df.company_name, impact_df.hops)})
            show_chart(network_figure(net_df, selected_name, hop_by_name, lang), key="chart_network")
        callout("contagion-network-meaning", t("contagion.network.meaning"), kind="note", label=t("badge.plain"))
        if not apply_news:
            callout("contagion-quant-only", t("contagion.quant_only"), kind="assume", label=t("badge.mode"))

    with window("contagion-impact", t("contagion.impact.title")):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(t("contagion.kpi.hop1"), impact_summary["hop1_count"], t("contagion.kpi.hop1_delta", n=impact_summary["hop2_plus_count"]))
        m2.metric(t("contagion.kpi.equity"), format_money(impact_summary["total_equity_writedown_usd"]))
        m3.metric(t("contagion.kpi.backlog"), format_money(impact_summary["total_revenue_backlog_usd"]))
        m4.metric(t("contagion.kpi.guarantee"), format_money(impact_summary["total_guarantee_call_usd"]))

        if impact_summary["undisclosed_direct_links_total"] > 0:
            st.caption(t("contagion.undisclosed_note", n=impact_summary["undisclosed_direct_links_total"]))

        if not impact_df.empty:
            callout("contagion-glossary", t("contagion.glossary"), kind="note", label=t("badge.glossary"))
            st.subheader(t("contagion.cards.title"), anchor=False)
            ranked_impact = impact_df.sort_values("contagion_score_news_adj", ascending=False).head(2)
            channel_labels = {
                "equity_writedown_usd": t("contagion.channel.equity"),
                "revenue_backlog_at_risk_usd": t("contagion.channel.backlog"),
                "guarantee_spv_call_usd": t("contagion.channel.guarantee"),
            }

            def primary_channel(impact_row):
                channel = max(channel_labels, key=lambda column: float(impact_row.get(column, 0) or 0))
                return channel_labels[channel]

            top_one = ranked_impact.iloc[0]
            top_two = ranked_impact.iloc[1] if len(ranked_impact) > 1 else None
            top_two_text = (
                t("contagion.story.top_two", company=top_two["company_name"], channel=primary_channel(top_two))
                if top_two is not None
                else ""
            )
            worst_quant = float(impact_df["scenario_drawdown_quant_pct"].min())
            worst_news = float(impact_df["scenario_drawdown_news_adj_pct"].min())
            news_shift = worst_news - worst_quant
            news_shift_text = (
                t("contagion.story.shift_worse", pp=abs(news_shift))
                if news_shift < 0
                else t("contagion.story.shift_change", pp=abs(news_shift))
            )
            callout("contagion-story", t(
                "contagion.story",
                company=selected_name,
                shock=shock_pct,
                hop1=int(impact_summary["hop1_count"]),
                hop2=int(impact_summary["hop2_plus_count"]),
                top_one=top_one["company_name"],
                top_one_channel=primary_channel(top_one),
                top_two=top_two_text,
                shift=news_shift_text,
                worst_quant=worst_quant,
                worst_news=worst_news,
            ), kind="note", label=t("badge.plain"))

            card_cols = st.columns(min(5, len(impact_df.head(5))))
            for card, (_, row) in zip(card_cols, impact_df.head(5).iterrows()):
                quant_dd = float(row["scenario_drawdown_quant_pct"])
                news_dd = float(row["scenario_drawdown_news_adj_pct"])
                cash_ebitda = (
                    f"{row['exposure_pct_of_cash']:.1f}% / {row['exposure_pct_of_ebitda']:.1f}%"
                    if pd.notna(row["exposure_pct_of_cash"]) and pd.notna(row["exposure_pct_of_ebitda"])
                    else t("common.not_disclosed_short")
                )
                if pd.notna(row.get("total_debt_usd", np.nan)):
                    total_debt = format_money(row["total_debt_usd"])
                elif row["ticker"] == RECENT_IPO_LABEL:
                    total_debt = t("contagion.card.debt_recent_ipo")
                else:
                    total_debt = t("contagion.card.debt_private")
                cash_v, ebitda_v = row.get("cash_usd", np.nan), row.get("ebitda_usd", np.nan)
                source_line = ""
                if pd.notna(cash_v) or pd.notna(ebitda_v):
                    source_line = t(
                        "contagion.card.source",
                        cash=format_money(cash_v) if pd.notna(cash_v) else "—",
                        ebitda=format_money(ebitda_v) if pd.notna(ebitda_v) else "—",
                        source=f"{row.get('data_source', '')} {row.get('fiscal_date_ending', '')}".strip(),
                    )
                with card:
                    st.html(
                        '<div class="ca-card">'
                        f'<p class="ca-card__head">{html.escape(str(row["company_name"]))} <code>{html.escape(ticker_label(row["ticker"]))}</code></p>'
                        f'<p class="ca-card__meta">{html.escape(t("contagion.card.meta", hop=int(row["hops"]), quant=row["contagion_score_quant"], news=row["contagion_score_news_adj"]))}</p>'
                        "<dl>"
                        f'<dt>{html.escape(t("contagion.card.equity"))}</dt><dd>{html.escape(format_money(row["equity_writedown_usd"]))}</dd>'
                        f'<dt>{html.escape(t("contagion.card.backlog"))}</dt><dd>{html.escape(format_money(row["revenue_backlog_at_risk_usd"]))}</dd>'
                        f'<dt>{html.escape(t("contagion.card.guarantee"))}</dt><dd>{html.escape(format_money(row["guarantee_spv_call_usd"]))}</dd>'
                        f'<dt>{html.escape(t("contagion.card.cash_ebitda"))}</dt><dd>{html.escape(cash_ebitda)}</dd>'
                        f'<dt>{html.escape(t("contagion.card.total_debt"))}</dt><dd>{html.escape(total_debt)}</dd>'
                        "</dl>"
                        + (f'<p class="ca-card__meta">{html.escape(source_line)}</p>' if source_line else "")
                        +
                        f'<p class="ca-card__seg">{html.escape(str(row["affected_business_segments"]))}</p>'
                        f'<div class="ca-card__dd"><span>{html.escape(t("contagion.card.drawdown"))}</span><b>{quant_dd:.1f}%</b></div>'
                        f'<small class="ca-card__meta">{html.escape(t("contagion.card.drawdown_delta", delta=news_dd - quant_dd, news=news_dd))}</small>'
                        "</div>"
                    )

        with st.expander(t("contagion.method.title")):
            st.markdown(t("contagion.method.body"))
        with st.expander(t("contagion.raw.title")):
            localized_table(
                net_df[[c for c in ["source_company", "target_company", "relationship_type", "amount", "evidence_status", "source_title"] if c in net_df.columns]],
                "rel",
                value_domains={"relationship_type": "rel", "evidence_status": "evidence"},
                max_height=420,
            )
            if not cycle_table_top.empty:
                localized_table(
                    describe_cycle_amounts(companies, relationships, cycle_table_top, confirmed_only=confirmed_only_scenario, data_dictionary=dictionary),
                    "cycle",
                )

    if impact_df.empty:
        callout("contagion-empty", t("contagion.empty"), kind="assume", label=t("badge.empty"))
    else:
        with window("contagion-chart", t("contagion.chart.window")):
            # Comparison chart: Quant-only vs News-adjusted contagion score
            model_col, score_col = t("contagion.chart.model"), t("contagion.chart.score")
            chart_df = impact_df.head(10).melt(
                id_vars=["company_name", "hops"],
                value_vars=["contagion_score_quant", "contagion_score_news_adj"],
                var_name=model_col,
                value_name=score_col,
            )
            chart_df[model_col] = chart_df[model_col].map({
                "contagion_score_quant": t("contagion.chart.quant"),
                "contagion_score_news_adj": t("contagion.chart.news"),
            })
            fig_cont = px.bar(
                chart_df,
                x=score_col,
                y="company_name",
                color=model_col,
                barmode="group",
                orientation="h",
                color_discrete_sequence=[COLORS["accent"], COLORS["risk"]],
                title=t("contagion.chart.title", company=selected_name, shock=shock_pct),
            )
            fig_cont.update_layout(height=440, yaxis={"categoryorder": "total ascending"}, yaxis_title="", bargap=0.25, bargroupgap=0.08)
            show_chart(fig_cont, key="chart_contagion")
            callout("contagion-two-bars", t("contagion.chart.why"), kind="note", label=t("badge.plain"))

        with window("contagion-table", t("contagion.table.title")):
            display_cols = [
                "company_name", "ticker", "hops",
                "contagion_score_quant", "contagion_score_news_adj",
                "equity_writedown_usd", "revenue_backlog_at_risk_usd", "guarantee_spv_call_usd",
                "exposure_pct_of_cash", "exposure_pct_of_ebitda",
                "scenario_drawdown_quant_pct", "scenario_drawdown_news_adj_pct",
                "affected_business_segments",
            ]
            disp = impact_df[display_cols].copy()
            disp["ticker"] = disp["ticker"].map(ticker_label)
            for money_col in ["equity_writedown_usd", "revenue_backlog_at_risk_usd", "guarantee_spv_call_usd"]:
                disp[money_col] = disp[money_col].apply(lambda v: format_money(v) if v > 0 else "—")
            localized_table(disp, "impact", max_height=520)
            st.caption(t("contagion.disclaimer"))

# ===========================================================================
# TAB 2: CLUSTER LENS (KBTU QIM LECTURE)
# ===========================================================================
with tab_cluster:
    with window("cluster-setup", t("cluster.title")):
        callout("cluster-warning", t("cluster.warning"), kind="assume", label=t("badge.read_first"))
        st.caption(t("cluster.why"))
        st.markdown(t("cluster.method"))
        cl_k = st.slider(t("cluster.k"), min_value=2, max_value=4, value=3, key="ctl_k")

    feats = build_risk_features(prices_token, prices, benchmark="SPY")
    z_feats, _, _ = standardize_features(feats)
    labels_k, _, wcss_k = kmeans_multistart(z_feats.to_numpy(), k=cl_k, nstart=100, seed=42)
    feats_plot = feats.copy()
    feats_plot["Cluster"] = [t("cluster.label", n=c + 1) for c in labels_k]
    feats_plot["Ticker"] = feats_plot.index

    with window("cluster-kmeans", t("cluster.kmeans.window")):
        col_left, col_right = st.columns(2)
        with col_left:
            fig_risk = px.scatter(
                feats_plot,
                x="ann_vol_pct",
                y="beta_vs_spy",
                color="Cluster",
                text="Ticker",
                size="ann_vol_pct",
                title=t("cluster.kmeans.title", k=cl_k),
                labels={"ann_vol_pct": t("cluster.axis.vol"), "beta_vs_spy": t("cluster.axis.beta"), "Cluster": t("cluster.axis.cluster"), "Ticker": t("cluster.axis.ticker")},
                category_orders={"Cluster": sorted(feats_plot["Cluster"].unique())},
            )
            fig_risk.update_traces(textposition="top center", marker=dict(line=dict(width=1.5, color=COLORS["surface"]), opacity=0.9))
            fig_risk.update_layout(height=420)
            show_chart(fig_risk, key="chart_risk_map", title_wrap=48)

        with col_right:
            k_eval = evaluate_k_with_null_band(z_feats.to_numpy(), k_values=[2, 3, 4], n_shuffles=200, nstart=50, seed=42)
            fig_sil = go.Figure()
            fig_sil.add_trace(go.Scatter(
                x=k_eval["k"], y=k_eval["silhouette_null_95"], mode="lines+markers",
                name=t("cluster.sil.null"), line=dict(color=COLORS["rule-strong"], dash="dash", width=2),
                marker=dict(size=7), fill="tozeroy", fillcolor=hex_to_rgba(COLORS["bar-strong"], 0.35),
            ))
            fig_sil.add_trace(go.Scatter(
                x=k_eval["k"], y=k_eval["silhouette_real"], mode="lines+markers",
                name=t("cluster.sil.real"), line=dict(color=COLORS["accent"], width=3), marker=dict(size=9),
            ))
            fig_sil.update_layout(
                title=t("cluster.sil.title"),
                xaxis_title=t("cluster.k"),
                yaxis_title=t("cluster.sil.y"),
                height=420,
                xaxis=dict(dtick=1),
            )
            show_chart(fig_sil, key="chart_silhouette", title_wrap=48)

        cluster_story = []
        for cluster_name, cluster_rows in feats_plot.groupby("Cluster", sort=True):
            members = ", ".join(cluster_rows["Ticker"].astype(str).tolist())
            avg_vol = float(cluster_rows["ann_vol_pct"].mean())
            cluster_story.append(t("cluster.story_item", name=cluster_name, members=members, vol=avg_vol))
        selected_k_eval = k_eval.loc[k_eval["k"] == cl_k].iloc[0]
        above_noise = bool(selected_k_eval["above_noise_band"])
        noise_beating_k = k_eval.loc[k_eval["above_noise_band"], "k"].astype(int).tolist()
        noise_result = t(
            "cluster.noise.beats" if above_noise else "cluster.noise.inside",
            k=cl_k, real=selected_k_eval["silhouette_real"], null=selected_k_eval["silhouette_null_95"],
        )
        if not above_noise and noise_beating_k:
            noise_result += " " + t("cluster.noise.alt", ks=", ".join(map(str, noise_beating_k)))
        callout("cluster-result", t("cluster.result", k=cl_k, story=" ".join(cluster_story), noise=noise_result), kind="note", label=t("badge.result"))

    hier = hierarchical_residual_clustering(prices, benchmark="SPY", k=cl_k)

    # Time stability ARI
    f_early = build_risk_features(prices_token, prices, start_date="2023-01-03", end_date="2024-12-31")
    f_late = build_risk_features(prices_token, prices, start_date="2025-01-01", end_date="2026-10-08")
    common_t = sorted(set(f_early.index) & set(f_late.index))
    z_e, _, _ = standardize_features(f_early.loc[common_t])
    z_l, _, _ = standardize_features(f_late.loc[common_t])
    le, _, _ = kmeans_multistart(z_e.to_numpy(), k=cl_k, nstart=100, seed=42)
    ll, _, _ = kmeans_multistart(z_l.to_numpy(), k=cl_k, nstart=100, seed=42)
    ari_time = adjusted_rand_index(le, ll)

    with window("cluster-ward", t("cluster.ward.title")):
        h1, h2, h3, h4 = st.columns(4)
        h1.metric(t("cluster.kpi.bets"), f"{hier['effective_independent_bets']} / {len(hier['tickers'])}")
        h2.metric(t("cluster.kpi.corr"), f"{hier['mean_raw_corr']:.2f} → {hier['mean_residual_corr']:.2f}")
        h3.metric(t("cluster.kpi.within"), f"{hier['within_cluster_corr']:.2f} vs. {hier['across_cluster_corr']:.2f}")
        h4.metric(t("cluster.kpi.ari"), f"{ari_time:.2f}")

        fig_hm = px.imshow(
            hier["raw_corr"],
            text_auto=".2f",
            color_continuous_scale=SEQUENTIAL_SCALE,
            zmin=0, zmax=1,
            title=t("cluster.heatmap.title"),
            labels={"x": t("cluster.axis.ticker"), "y": t("cluster.axis.ticker"), "color": t("cluster.heatmap.color")},
        )
        fig_hm.update_layout(height=640, xaxis=dict(showgrid=False), yaxis=dict(showgrid=False))
        fig_hm.update_traces(xgap=2, ygap=2, textfont=dict(family="IBM Plex Mono, monospace", size=10))
        show_chart(fig_hm, key="chart_corr_heatmap")
        raw_corr = hier["raw_corr"]
        pair_values = [
            (float(raw_corr.iloc[i, j]), str(raw_corr.index[i]), str(raw_corr.columns[j]))
            for i in range(len(raw_corr)) for j in range(i + 1, len(raw_corr.columns))
        ]
        pair_story = "; ".join(
            f"{left}–{right} ({corr:.3f})" for corr, left, right in sorted(pair_values, reverse=True)[:2]
        )
        callout("cluster-meaning", t(
            "cluster.ward.meaning",
            n=len(hier["tickers"]),
            bets=hier["effective_independent_bets"],
            raw=hier["mean_raw_corr"],
            resid=hier["mean_residual_corr"],
            within=hier["within_cluster_corr"],
            across=hier["across_cluster_corr"],
            pairs=pair_story,
            ari=ari_time,
        ), kind="note", label=t("badge.plain"))

    with window("cluster-oos", t("cluster.oos.title")):
        oos_df, oos_info = oos_cluster_portfolio_comparison(prices, benchmark="SPY", split_date="2025-01-01", k=cl_k)
        localized_table(oos_df, "oos", value_domains={"Portfolio": "portfolio"})
        sharpe_col = next(col for col in oos_df.columns if "sharpe" in str(col).lower())
        dd_col = next(col for col in oos_df.columns if "drawdown" in str(col).lower())
        portfolio_col = next(col for col in oos_df.columns if "portfolio" in str(col).lower() or "strategy" in str(col).lower())
        best_row = oos_df.loc[oos_df[sharpe_col].idxmax()]
        crp_row = oos_df[oos_df[portfolio_col].astype(str).str.contains("Cluster Risk Parity", case=False, na=False)].iloc[0]
        st.caption(t("cluster.oos.caption", train=date_range(oos_info["train_window"]), test=date_range(oos_info["test_window"])))
        callout("cluster-oos-result", t(
            "cluster.oos.note",
            best=t.value("portfolio", best_row[portfolio_col]),
            best_sharpe=best_row[sharpe_col],
            best_dd=best_row[dd_col],
            crp_sharpe=crp_row[sharpe_col],
            crp_dd=crp_row[dd_col],
        ), kind="note", label=t("badge.result"))

# ===========================================================================
# TAB 3: DATA & TRUST (sources, formulas, checks) + Rule Lab live example (GA2)
# ===========================================================================
with tab_rule:
    basket_df = build_equal_weight_basket(prices_token, prices, ["AMD", "MSFT", "NVDA"])
    price_series = basket_df["basket_price"]
    canary_ok = run_canary_lookahead_test(price_series, lookback=20, split_idx=120)

    # --- Data & Trust: counts read from the loaded data, formulas from src/ -----------
    _tickers = [str(x) for x in companies["public_ticker"].dropna() if str(x).strip()]
    _evidence = relationships["evidence_status"].astype(str).str.lower()
    _dates = pd.to_datetime(prices["date"])
    _trials_df = pd.read_csv(BASE_DIR / "trials.csv") if (BASE_DIR / "trials.csv").exists() else pd.DataFrame(columns=["sample"])
    trust_counts = {
        "n_nodes": len(companies),
        "n_edges": len(relationships),
        "n_noamt": int(pd.to_numeric(relationships["amount"], errors="coerce").isna().sum()),
    }
    if not live_mode:
        trust_mode = t("trust.mode.offline")
    elif "fallback" in str(price_status).lower():
        trust_mode = t("trust.mode.fallback")
    else:
        trust_mode = t("trust.mode.live")

    with window("trust-sources", t("trust.s1.title")):
        callout("trust-intro", t("trust.intro"), kind="note", label=t("badge.plain"))
        st.markdown(t(
            "trust.s1.network", **trust_counts,
            n_public=len(_tickers), tickers=", ".join(_tickers),
            n_conf=int((_evidence == "confirmed").sum()), n_prov=int((_evidence == "provisional").sum()),
            n_sec=int(relationships["source_url"].astype(str).str.contains("sec.gov", regex=False).sum()),
        ))
        st.markdown(t("trust.s1.fin"))
        st.markdown(t("trust.s1.private"))
        st.markdown(t(
            "trust.s1.prices", n_tickers=prices["ticker"].nunique(),
            d0=str(_dates.min().date()), d1=str(_dates.max().date()), n_dates=_dates.nunique(), mode=trust_mode,
        ))
        st.markdown(t("trust.s1.extra"))
        st.markdown(t("trust.s1.spx"))
        st.markdown(t("trust.s1.news"))

    # LaTeX of what the code computes (language-neutral math; constants as in src/).
    TRUST_LATEX = {
        "crash": [
            r"h^{(1)}_i=\min\Big(0.95,\;\max\big(\min(0.85,\;0.45\,\tfrac{D_i}{\max(E_i,\,10^{9})}),\;\min(0.35,\;0.12\,c_i+0.06\,u_i)\,s\big)\Big)",
            r"h^{(k)}_i=\min\Big(0.60,\;\frac{\delta\sum_{n\in N_{k-1}(i)}h_n}{\sqrt{|N_{k-1}(i)|}}\Big),\qquad k=2,3",
            r"\mathrm{DD}_i=-\min\big(65,\;|\bar r^{\,5\%}_i|\,(1.2+2.5\,h_i)\big)",
            r"\mathrm{DD}^{\mathrm{news}}_i=-\min\big(75,\;|\mathrm{DD}_i|\,(1-0.25\,(0.6\,\sigma_i+0.4\,\sigma_f))\big)",
        ],
        "cluster": [
            r"\mathrm{CAGR}_i=W_{i,T}^{\,1/Y}-1,\quad \sigma_i=\mathrm{sd}(r_i)\sqrt{252},\quad \beta_i=\frac{\mathrm{Cov}(r_i,r_{\mathrm{SPY}})}{\mathrm{Var}(r_{\mathrm{SPY}})},\quad \mathrm{MDD}_i=\min_t\Big(\frac{W_{i,t}}{\max_{s\le t}W_{i,s}}-1\Big)",
            r"\min_{C_1,\dots,C_k}\sum_{j=1}^{k}\sum_{i\in C_j}\lVert z_i-\mu_j\rVert^2,\qquad \mathrm{keep}\iff \mathrm{Sil}(k)>Q_{95\%}\big(\mathrm{Sil}^{\mathrm{shuffled}}_{1..200}(k)\big)",
            r"d_{ij}=\sqrt{2\,(1-\rho^{\mathrm{res}}_{ij})},\qquad N_{\mathrm{eff}}=\exp\Big(-\sum_k p_k\ln p_k\Big),\quad p_k=\frac{\lambda_k}{\sum_m\lambda_m}",
        ],
        "bubble": [
            r"y_t=\ln P_t,\qquad \Delta y_t=\alpha+\beta\,y_{t-1}+\varepsilon_t,\qquad \mathrm{BSADF}_{r_2}(r_0)=\sup_{r_1\in[0,\,r_2-r_0]}\mathrm{ADF}_{r_1}^{\,r_2},\quad r_0=0.01+\frac{1.8}{\sqrt{T}}",
            r"S_t=0.25\,Z^{\mathrm{vol}}_t+0.25\,Z^{\mathrm{turn}}_t+0.25\,Z^{\mathrm{acc}}_t+0.25\,Z^{\mathrm{cred}}_t,\qquad P(\mathrm{crash}\mid S_t)=\frac{1}{1+e^{-(1.936+0.840\,S_t)}}",
            r"\mathrm{OFF}\iff \mathrm{HY\,HPC}<350\ \mathrm{bps}\;\wedge\;\mathrm{BSADF}_t<\mathrm{CV}^{90}_t",
        ],
        "domino": [
            r"y_t=c+\sum_{l=1}^{p}\Phi_l\,y_{t-l}+u_t,\qquad \theta^{g}_{ij}(H)=\frac{\sigma_{jj}^{-1}\sum_{h=0}^{H-1}(e_i'A_h\Sigma e_j)^2}{\sum_{h=0}^{H-1}e_i'A_h\Sigma A_h'e_i},\qquad \tilde\theta_{ij}=\frac{\theta^{g}_{ij}}{\sum_{j}\theta^{g}_{ij}}",
            r"\mathrm{TCI}=\frac{100}{N}\sum_{i\ne j}\tilde\theta_{ij},\quad \mathrm{From}_i=100\sum_{j\ne i}\tilde\theta_{ij},\quad \mathrm{To}_j=100\sum_{i\ne j}\tilde\theta_{ij},\quad \mathrm{Net}_i=\mathrm{To}_i-\mathrm{From}_i",
            r"W_{ij}=\min\Big(1,\frac{\mathrm{LGD}\cdot A_{ij}}{E_j}\Big),\quad h_j(t+1)=\min\Big(1,\;h_j(t)+\sum_{i\in D(t)}W_{ij}\,h_i(t)\Big),\quad \mathrm{DR}_i=\sum_{j\ne i}\big(h_j(T)-h_j(0)\big)\,v_j",
            r"1+\Delta P_i=(1+\mathrm{shock}_{\mathrm{tier}(i)})\,(1-k\,\Delta h_i),\qquad \Delta\mathrm{SPX}=\sum_{i\in\mathrm{AI}}w_i\,\Delta P_i+\beta_{\mathrm{spill}}\Big(1-\sum_i w_i\Big)\overline{\Delta P}_{\mathrm{AI}}",
            r"w=\arg\min_{w\ge 0}\lVert r_{\mathrm{SPY}}-R_{\mathrm{AI}}\,w\rVert^2\ (252\ \mathrm{days}),\qquad \beta_{\mathrm{spill}}=\mathrm{clip}\Big(\frac{\mathrm{Cov}(x,\epsilon)}{\mathrm{Var}(x)},\,0,\,0.63\Big)\ \mathrm{on}\ x\le Q_{10\%}",
        ],
        "analog": [
            r"I_t=100\cdot\frac{P_t}{P_{t^\ast-504}},\qquad x=t-t^\ast,\quad t^\ast=\arg\max_{s\le\mathrm{today}}P_s",
            r"\mathrm{DD}=\frac{P_{\mathrm{trough}}}{P_{\mathrm{peak}}}-1,\qquad \varepsilon_{\mathrm{SPX/IXIC}}=\frac{\mathrm{DD}_{\mathrm{GSPC}}}{\mathrm{DD}_{\mathrm{IXIC}}}",
        ],
        "rule": [
            r"\mathrm{SMA}_L(t)=\frac{1}{L}\sum_{k=0}^{L-1}P_{t-k},\qquad \mathrm{signal}_t=\mathbb{1}\big[P_t>\mathrm{SMA}_L(t)\big],\qquad \mathrm{position}_t=\mathrm{signal}_{t-1}",
            r"r^{\mathrm{net}}_t=\mathrm{pos}_t\,r_t+(1-\mathrm{pos}_t)\,\frac{r_f}{252}-c\,|\mathrm{pos}_t-\mathrm{pos}_{t-1}|",
            r"\mathrm{CAGR}=W_T^{\,1/\mathrm{years}}-1,\quad \mathrm{MaxDD}=\min_t\Big(\frac{W_t}{\max_{s\le t}W_s}-1\Big),\quad \mathrm{Sharpe}=\frac{\overline{r-r_f}}{\mathrm{sd}(r-r_f)}\sqrt{252},\quad \mathrm{SE}_{\mathrm{Lo}}=\sqrt{\frac{1+\tfrac12\mathrm{SR}_d^2}{n}}\sqrt{252}",
            r"\Delta\mathrm{SR}^{*b}=\mathrm{SR}(r^{\mathrm{rule}}_{I_b})-\mathrm{SR}(r^{\mathrm{bench}}_{I_b}),\ b=1..2000,\qquad \mathrm{CI}_{95\%}=\big[Q_{2.5\%}(\Delta\mathrm{SR}^{*}),\,Q_{97.5\%}(\Delta\mathrm{SR}^{*})\big]",
        ],
    }
    with window("trust-math", t("trust.s2.title")):
        for _key in ("crash", "cluster", "bubble", "domino", "analog", "rule"):
            st.subheader(t(f"trust.m.{_key}.title"), anchor=False)
            st.markdown(t(f"trust.m.{_key}.text"))
            for _expr in TRUST_LATEX[_key]:
                st.latex(_expr)
            st.caption(t(f"trust.m.{_key}.params"))
            if _key == "bubble":
                st.markdown(f"**{t('trust.trig.title')}**")
                table(pd.DataFrame([
                    {
                        t("trust.trig.col.n"): _i,
                        t("trust.trig.col.name"): t(f"trust.trig.{_trig}.name"),
                        t("trust.trig.col.metric"): t(f"trust.trig.{_trig}.metric"),
                        t("trust.trig.col.amber"): t(f"trust.trig.{_trig}.amber"),
                        t("trust.trig.col.red"): t(f"trust.trig.{_trig}.red"),
                    }
                    for _i, _trig in enumerate(("hy", "basis", "crwv", "bsadf", "supply"), start=1)
                ]))

    with window("trust-checks", t("trust.s3.title")):
        callout("trust-canary", t(
            "trust.s3.canary", status=t("rule.canary.pass") if canary_ok else t("rule.canary.fail"),
            split=120, lookback=20, n_trials=len(_trials_df), n_train=int((_trials_df["sample"] == "train").sum()),
        ), kind="note", label=t("rule.canary"))
        trust_ci_slot = st.container()  # filled once the interactive backtest below has run
        st.markdown(t("trust.s3.repro"))
        callout("trust-stress", t("trust.s3.stress"), kind="assume", label=t("badge.assumption"))

    with window("trust-limits", t("trust.s4.title")):
        st.markdown(t("trust.s4.list", **trust_counts))

    rule_example = st.expander(t("rule.live_example"))

    with rule_example, window("rule-setup", t("rule.title")):
        callout("rule-one-line", t("rule.one_line"), kind="note", label=t("badge.rule"))
        st.caption(t("rule.why"))
        st.markdown(t("rule.desc"))
        callout("rule-inputs", t("rule.assumptions"), kind="assume", label=t("badge.assumption"))
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            rule_L = st.select_slider(t("rule.sma"), options=[60, 80, 100, 120, 140], value=100, key="ctl_sma")
        with r2:
            rule_cost = st.select_slider(t("rule.cost"), options=[0.0, 10.0, 25.0, 50.0], value=10.0, key="ctl_cost")
        with r3:
            rule_rf = st.number_input(t("rule.rf"), 0.0, 15.0, 4.0, 0.25, key="ctl_rf")
        with r4:
            st.metric(t("rule.canary"), t("rule.canary.pass") if canary_ok else t("rule.canary.fail"), t("rule.canary.delta"), delta_color="off")

    bt = run_rule_backtest(price_series, lookback=rule_L, cost_bps=rule_cost, risk_free_annual_pct=rule_rf)
    e1 = summarize_strategy(bt, risk_free_annual_pct=rule_rf)
    e2 = paired_block_bootstrap_sharpe_diff(bt["net_return"], bt["benchmark_return"], risk_free_annual_pct=rule_rf)
    e3, breakeven_bps = cost_sensitivity_and_breakeven(price_series, lookback=rule_L, risk_free_annual_pct=rule_rf)
    e4 = subperiod_and_startdate_check(price_series, lookback=rule_L, cost_bps=rule_cost, risk_free_annual_pct=rule_rf)
    e5 = parameter_neighbors_check(price_series, center_lookback=rule_L, cost_bps=rule_cost, risk_free_annual_pct=rule_rf)
    e8 = downside_risk_summary(bt)
    e1_columns = {str(column).lower(): column for column in e1.columns}
    strategy_col = next(column for name, column in e1_columns.items() if "strategy" in name or "portfolio" in name)
    def e1_metric(row_terms, column_terms):
        column = next(column for name, column in e1_columns.items() if any(term in name for term in column_terms))
        row = e1[e1[strategy_col].astype(str).str.contains("|".join(row_terms), case=False, na=False)].iloc[0]
        return float(row[column])
    rule_cagr, benchmark_cagr = e1_metric(["rule"], ["cagr"]), e1_metric(["benchmark", "buy"], ["cagr"])
    rule_vol, benchmark_vol = e1_metric(["rule"], ["vol"]), e1_metric(["benchmark", "buy"], ["vol"])
    rule_dd, benchmark_dd = e1_metric(["rule"], ["drawdown"]), e1_metric(["benchmark", "buy"], ["drawdown"])
    rule_switches = e1_metric(["rule"], ["switch"])
    e8_columns = {str(column).lower(): column for column in e8.columns}
    worst_month_col = next(column for name, column in e8_columns.items() if "worst" in name and "month" in name)
    var_col = next(column for name, column in e8_columns.items() if "var" in name)
    e8_row = e8.iloc[0]

    with trust_ci_slot:
        callout("trust-ci", t(
            "trust.s3.ci", L=rule_L, cost=rule_cost, rf=rule_rf,
            diff=e2["sharpe_diff"], lo=e2["ci_low"], hi=e2["ci_high"],
            zero=t("common.yes") if bool(e2["zero_inside"]) else t("common.no"),
        ), kind="note", label=t("badge.verdict"))

    with rule_example, window("rule-verdict", t("rule.verdict.window")):
        callout("rule-summary", t(
            "rule.summary",
            L=rule_L, cost=rule_cost, rf=rule_rf,
            rule_cagr=rule_cagr, bench_cagr=benchmark_cagr,
            rule_vol=rule_vol, bench_vol=benchmark_vol,
            rule_dd=rule_dd, bench_dd=benchmark_dd,
            switches=rule_switches,
            diff=e2["sharpe_diff"], lo=e2["ci_low"], hi=e2["ci_high"],
            zero=t("common.yes") if bool(e2["zero_inside"]) else t("common.no"),
            breakeven=breakeven_bps,
            worst_month=e8_row[worst_month_col], var=e8_row[var_col],
        ), kind="note", label=t("badge.inputs"))
        verdict = t(
            "rule.e2.inside" if bool(e2["zero_inside"]) else "rule.e2.outside",
            lo=e2["ci_low"], hi=e2["ci_high"], diff=e2["sharpe_diff"],
        )
        callout("rule-verdict", f"**{t('rule.verdict.label')}:** {verdict}", kind="note", label=t("badge.verdict"))

    with rule_example, window("rule-e1", t("rule.e1.title")):
        localized_table(e1, "e1", value_domains={"Strategy": "strategy"})
        callout("rule-e1-note", t("rule.e1.note"), kind="note", label=t("badge.plain"))
        rule_label, bench_label = t("rule.curve.rule", L=rule_L, cost=rule_cost), t("rule.curve.bench")
        date_col, value_col, strategy_col_name = t("common.date"), t("rule.curve.value"), t("rule.curve.strategy")
        eq_df = pd.DataFrame({
            date_col: bt.index,
            rule_label: bt["rule_wealth"].to_numpy() * 100,
            bench_label: bt["benchmark_wealth"].to_numpy() * 100,
        }).melt(id_vars=date_col, var_name=strategy_col_name, value_name=value_col)
        fig_eq = px.line(eq_df, x=date_col, y=value_col, color=strategy_col_name, color_discrete_sequence=[COLORS["accent"], COLORS["rule-strong"]], title=t("rule.curve.title", L=rule_L))
        fig_eq.update_traces(line=dict(dash="dash", width=1.8), selector=dict(name=bench_label))
        fig_eq.update_traces(line=dict(width=2.4), selector=dict(name=rule_label))
        fig_eq.update_layout(height=400, hovermode="x unified")
        show_chart(fig_eq, key="chart_equity_curve")

    with rule_example, window("rule-e3e8", t("rule.e3e8.window")):
        c_e3, c_e8 = st.columns(2)
        with c_e3:
            st.subheader(t("rule.e3.title", bps=breakeven_bps), anchor=False)
            localized_table(e3, "e3")
        with c_e8:
            st.subheader(t("rule.e8.title"), anchor=False)
            localized_table(e8, "e8", value_domains={"Strategy": "strategy"})
        callout("rule-e3e8-note", t("rule.e3e8.note"), kind="note", label=t("badge.plain"))

    with rule_example, window("rule-e4e5", t("rule.e4e5.window")):
        c_e4, c_e5 = st.columns(2)
        with c_e4:
            st.subheader(t("rule.e4.title"), anchor=False)
            e4_shown = e4.copy()
            e4_shown["Subperiod"] = e4_shown["Subperiod"].map(localize_subperiod)
            localized_table(e4_shown, "e4")
        with c_e5:
            st.subheader(t("rule.e5.title"), anchor=False)
            localized_table(e5, "e5", value_domains={"Role": "role"})

    # Load script-generated E6 & trials ledger
    e6_path = BASE_DIR / "evidence" / "e6_splits.csv"
    trials_path = BASE_DIR / "trials.csv"
    if e6_path.exists() or trials_path.exists():
        with rule_example, window("rule-e6e7", t("rule.e6e7.window")):
            if e6_path.exists():
                st.subheader(t("rule.e6.title"), anchor=False)
                localized_table(pd.read_csv(e6_path), "e6", value_domains={"Split": "split"})
            if trials_path.exists():
                if st.toggle(t("rule.e7.title"), key="ctl_trials"):  # expanders cannot nest
                    localized_table(pd.read_csv(trials_path), "trials", value_domains={"sample": "split"})

# ===========================================================================
# TAB 4: DAILY AI NEWS & SENTIMENT AGENT (10:00 ALMATY)
# ===========================================================================
with tab_news:
    news_items = news_feed.get("items", [])
    verified_count = sum(bool(item.get("include_in_base_forecast", False)) for item in news_items)
    flagged_count = len(news_items) - verified_count
    with window("news-agent", t("news.title")):
        callout("news-status", t("news.status", verified=verified_count, flagged=flagged_count, run=news_feed.get("last_run_almaty", "N/A")), kind="note", label=t("badge.feed"))
        st.caption(t("news.why"))
        st.markdown(t("news.desc"))
        callout("news-tiers", t("news.tiers"), kind="assume", label=t("badge.filter"))

        col_btn, col_info = st.columns([1.3, 3], vertical_alignment="center")
        with col_btn:
            if st.button(t("news.scan"), key="btn_news_scan"):
                with st.spinner(t("news.scanning")):
                    news_feed = run_daily_update()
                    st.success(t("news.updated", run=news_feed["last_run_almaty"]))
        with col_info:
            raw_schedule = news_feed.get("schedule")
            schedule_text = t.value("schedule", raw_schedule) if raw_schedule else t("news.schedule_default")
            st.caption(t("news.schedule", run=news_feed.get("last_run_almaty", "N/A"), schedule=schedule_text))

    # Show per-company sentiment summary
    cid_to_name = dict(zip(companies["company_id"].astype(str), companies["company_name"].astype(str)))
    if sentiment_map:
        company_col, sentiment_col = t("news.sent.company"), t("news.sent.score")
        sent_df = pd.DataFrame([
            {company_col: cid_to_name.get(cid, cid), sentiment_col: sc}
            for cid, sc in sentiment_map.items()
        ]).sort_values(sentiment_col)
        with window("news-sentiment", t("news.sent.title")):
            fig_sent = px.bar(
                sent_df, x=sentiment_col, y=company_col, orientation="h",
                color=sentiment_col, color_continuous_scale=DIVERGING_SCALE, range_color=[-1, 1],
            )
            fig_sent.update_layout(height=360, yaxis_title="", margin=dict(t=24))
            show_chart(fig_sent, key="chart_sentiment")

    with window("news-feed", t("news.feed.title")):
        feed_html = []
        for item in news_feed.get("items", []):
            tier = str(item.get("credibility_tier", ""))
            included = bool(item.get("include_in_base_forecast", False))
            if tier.startswith("Tier 1"):
                tier_badge = badge(t("news.badge.verified"), "ok")
            elif tier.startswith("Tier 2"):
                tier_badge = badge(t("news.badge.trade"), "info")
            else:
                tier_badge = badge(t("news.badge.rumor"), "warn")
            title = html.escape(str(item.get("title", "")))
            url = str(item.get("source_url", ""))
            if included and url.startswith(("http://", "https://")):
                title = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{title}</a>'
            affected = ", ".join(cid_to_name.get(c, c) for c in item.get("affected_company_ids", []))
            score = float(item.get("sentiment_score", 0.0) or 0.0)
            meta = (
                f'<span>{html.escape(t("news.item.source"))}: <i>{html.escape(str(item.get("source_name", "")))}</i> ({html.escape(str(item.get("published_date", "")))})</span>'
                f'<span>{html.escape(t("news.item.sentiment"))}: <span class="ca-news__score">{score:+.2f}</span></span>'
                f'<span>{html.escape(t("news.item.entities"))}: {html.escape(affected)}</span>'
            )
            css = "ca-news" if included else "ca-news ca-news--rumor"
            excluded = "" if included else " " + badge(t("news.badge.excluded"), "assume")
            feed_html.append(
                f'<article class="{css}">{tier_badge}{excluded}'
                f'<p class="ca-news__title">{title}</p><p class="ca-news__meta">{meta}</p>'
                f'<p class="ca-news__body">{html.escape(str(item.get("analytical_takeaway", "")))}</p></article>'
            )
        st.html("".join(feed_html) or f"<p>{html.escape(t('news.feed.empty'))}</p>")

# ===========================================================================
# TABS 5-7: CIRCULAR ALPHA v3 (Bubble Radar, Domino & S&P 500, 2000–2002 Analog)
# ===========================================================================
_v3_context: dict = {}
with tab_bubble:
    _v3_context.update(render_bubble_tab(t) or {})
with tab_domino:
    _v3_context.update(render_domino_tab(t) or {})
with tab_analog:
    _v3_context.update(render_analog_tab(t) or {})

# Sidebar Alpha-chan Monitor: mood and line read from the scenario already computed above.
_reds = _v3_context.get("bubble_radar", {}).get("red_triggers")
_worst = float(impact_df["scenario_drawdown_quant_pct"].min()) if not impact_df.empty else None
_mood = mascot_mood(shock_pct, _worst, _reds)
if _worst is None:
    _line = t("mascot.monitor.line.empty", company=selected_name, shock=shock_pct)
else:
    _top = impact_df.sort_values("scenario_drawdown_quant_pct").iloc[0]
    _line = t(
        f"mascot.monitor.line.{_mood}",
        company=selected_name, shock=shock_pct, top=str(_top["company_name"]), dd=abs(_worst),
    )
if _reds:
    _line += " " + t("mascot.monitor.line.bubble", reds=_reds)
with monitor_slot:
    render_status_monitor(t, _mood, _line)

# Floating offline guide: values are assembled from the live Tab 1 scenario.
_mascot_context = {"current_tab_insights": "Cluster Lens, Rule Lab, and News Agent are available in the tabs."}
if "selected_name" in locals():
    _mascot_context.update({"selected_company": selected_name, "shock_pct": shock_pct})
if "impact_df" in locals() and not impact_df.empty:
    _mascot_context["top_impacted_company"] = str(impact_df.iloc[0].get("company_name", "connected companies"))
if "impact_summary" in locals():
    _mascot_context["tab_1_insights"] = f"{impact_summary.get('hop1_count', 0)} direct and {impact_summary.get('hop2_plus_count', 0)} indirect impacts"
if "impact_summary" in locals():
    _mascot_context["top_impacted_dollar_channels"] = {
        "equity_write_downs": impact_summary.get("total_equity_writedown_usd", "unavailable"),
        "revenue_backlog": impact_summary.get("total_revenue_backlog_usd", "unavailable"),
        "guarantees_spv": impact_summary.get("total_guarantee_call_usd", "unavailable"),
    }
if "hier" in locals():
    _mascot_context["cluster_lens"] = {"effective_bets": hier.get("effective_independent_bets", "unavailable"), "ARI": locals().get("ari_time", "unavailable")}
if "e2" in locals():
    _mascot_context["rule_lab"] = {"Sharpe_difference": e2.get("sharpe_diff", "unavailable"), "CI": [e2.get("ci_low", "unavailable"), e2.get("ci_high", "unavailable")]}
_mascot_context["verified_news_count"] = sum(bool(item.get("include_in_base_forecast", False)) for item in news_feed.get("items", []))
_mascot_context.update(_v3_context)  # v3: appended keys only; existing keys unchanged
st.session_state.alpha_context = _mascot_context
render_mascot(lang, _mascot_context)
