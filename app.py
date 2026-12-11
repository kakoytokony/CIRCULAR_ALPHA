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
from src.contagion import BUSINESS_LINE_MAP, DEFAULT_BUSINESS_LINE, RECENT_IPO_LABEL, run_contagion_stress_test

# Display-only: the engine writes English business-line labels joined by "; ". Map each label back to
# its (company, channel) and show one short plain-language sentence per card instead (RU/EN).
_SEG_CHANNEL = {**{v: ch for ch, v in DEFAULT_BUSINESS_LINE.items()}, **{v: ch for (_, ch), v in BUSINESS_LINE_MAP.items()}}


def _segment_text(row) -> str:
    raw = str(row.get("affected_business_segments", "") or "")
    hop = int(row.get("hops", 1) or 1)
    if hop >= 2:
        return t("contagion.seg.indirect", hop=hop)
    cid = str(row.get("company_id", ""))
    phrases = []
    for part in raw.split("; "):
        ch = _SEG_CHANNEL.get(part.strip())
        if ch is None:
            continue
        key = f"contagion.seg.{cid}.{ch}" if (cid, ch) in BUSINESS_LINE_MAP else f"contagion.seg.default.{ch}"
        if (phrase := t(key)) not in phrases:
            phrases.append(phrase)
    if not phrases:
        return t("contagion.seg.fallback")
    text = phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + t("contagion.seg.and") + phrases[-1]
    return text[0].upper() + text[1:] + "."


def _usd_short(value: float) -> str:
    """Compact card amount: $23.98B / $640.5M."""
    v = float(value)
    for div, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(v) >= div:
            return f"${v / div:,.2f}{unit}"
    return f"${v:,.0f}"
from src.v3_tabs import render_analog_tab, render_bubble_tab, render_domino_tab
from src.live_data import load_prices_with_live_option
from src.news_agent import (
    get_company_sentiment_map,
    refresh_if_stale,
    run_daily_update,
    sort_news_items,
)


@st.cache_data(ttl=21600, show_spinner=False)
def _load_news_cached() -> dict:
    """Cached for 6 h. On a cache miss: read data/news_feed.json and, only if it is older than 6 h,
    refresh it once (parallel RSS, hard 8 s budget; on failure the local file is returned).
    Every other visit in those 6 h is served from memory with no network calls."""
    feed = refresh_if_stale()
    return {**feed, "items": sort_news_items(feed.get("items", []))}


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
news_feed = _load_news_cached()  # 6 h cache; auto-refreshes a stale file once on a cache miss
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

# ---------------------------------------------------------------------------
# AI Runner mini-game: 100% client-side canvas; the server only ships a cached JSON of real price paths.
# ---------------------------------------------------------------------------
_RUNNER_AI_TICKERS = ("NVDA", "MSFT", "ORCL", "AMD", "AVGO", "META", "GOOGL", "AMZN")
_RUNNER_JS_KEYS = (
    "title", "sub", "hint", "sound_on", "sound_off", "fullscreen", "reset", "retry", "change",
    "days", "days_one", "days_few", "days_many", "phase_line", "sign", "cause_bankrupt_name", "cause_bankrupt_info",
    "track_endless", "track_endless_desc", "ph_rally", "ph_overheat", "ph_rebound", "day_n",
    "best", "best_day_one", "best_day_many", "new_best",
    "capital", "shield", "track_dotcom", "track_dotcom_desc", "track_ai", "track_ai_desc",
    "track_crwv", "track_crwv_desc", "over_title", "win_title", "summary", "cause_line", "win_line",
    "t_div", "t_gpu", "t_lev", "t_shield", "t_block",
    "ph_dc_pump", "ph_dc_mania", "ph_dc_peak", "ph_dc_crack", "ph_dc_margin", "ph_dc_capit",
    "ph_high", "ph_pump", "ph_corr", "ph_crash", "ph_stress",
    "c_win_gain", "c_win_loss", "c_gain", "c_small", "c_big", "c_bankrupt",
)
# Real events per track: [id, real date or None, fixed sign label or None]. Dated events appear near
# that date on the chart; proper-noun signs (same in every language) carry a fixed label.
_RUNNER_EVENTS = {
    "dotcom": [["fed", "1999-06-30", None], ["msft", "2000-04-03", None], ["pets", "2000-11-07", "PETS.COM"],
               ["enron", "2001-12-02", "ENRON"], ["wcom", "2002-06-25", "WORLDCOM"]],
    "ai": [["openai", "2023-11-17", "OPENAI"], ["carry", "2024-08-05", "CARRY TRADE"], ["deepseek", "2025-01-27", "DEEPSEEK"],
           ["tariffs", "2025-04-03", None], ["chipban", None, None]],
    "crwv": [["gpudebt", None, None], ["client", None, None], ["rate", None, None], ["dcdelay", None, None], ["spv", None, None]],
}
_RUNNER_JS_KEYS += tuple(
    f"ev_{ev_id}_{part}"
    for events in _RUNNER_EVENTS.values() for ev_id, _, fixed in events
    for part in (("name", "info", "story") if fixed else ("label", "name", "info", "story"))
) + (
    "diary_title", "diary_hint", "sec_dotcom", "sec_ai", "sec_crwv", "new_badge", "ach_title", "flag",
) + tuple(
    f"ach_{a}_{part}" for a in ("first", "burned", "win_dotcom", "win_ai", "win_crwv", "historian") for part in ("name", "desc")
)
# Alpha-chan sprite sheet: 6 frames of 49x64 (0-3 run, 4 jump, 5 hit), background removed, PNG-8.
_RUNNER_SPRITE_B64 = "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"


@st.cache_data(show_spinner=False)
def _runner_tracks_json() -> str:
    """Real price paths for the three runner tracks (read once, cached)."""
    import json

    raw = Path(__file__).resolve().parent / "data" / "raw"
    dc = pd.read_csv(raw / "dotcom_1998_2003.csv", usecols=["date", "adjusted_close", "ticker"])
    dc = dc[(dc["ticker"] == "^IXIC") & (dc["date"] >= "1999-01-01") & (dc["date"] <= "2002-12-31")].sort_values("date")
    ai = pd.concat(
        [pd.read_csv(raw / f"{tk}.csv", usecols=["date", "adjusted_close"]).set_index("date")["adjusted_close"].rename(tk)
         for tk in _RUNNER_AI_TICKERS],
        axis=1,
    ).sort_index().ffill().dropna()
    ai = (ai / ai.iloc[0]).mean(axis=1) * 100  # equal-weight AI basket, start = 100
    cw = pd.read_csv(raw / "CRWV.csv", usecols=["date", "adjusted_close"]).sort_values("date")
    # Stress tail: an explicit hypothetical -78% collapse over 80 trading days after the last real close.
    steps = np.arange(1, 81)
    noise = np.random.default_rng(7).standard_normal(80)
    last_close = float(cw["adjusted_close"].iloc[-1])
    tail = last_close * (1 - 0.78 * (steps / 80) ** 0.7) * (1 + 0.035 * noise)
    tail_dates = pd.bdate_range(pd.Timestamp(cw["date"].iloc[-1]) + pd.Timedelta(days=1), periods=80).strftime("%Y-%m-%d")

    def pack(dates, values, **extra):
        return {"d": [str(d) for d in dates], "v": [round(float(v), 4) for v in values], **extra}

    tracks = {
        "dotcom": pack(dc["date"], dc["adjusted_close"], ph=[
            ["1999-01-01", "ph_dc_pump"], ["1999-10-01", "ph_dc_mania"], ["2000-03-01", "ph_dc_peak"],
            ["2000-04-15", "ph_dc_crack"], ["2001-01-01", "ph_dc_margin"], ["2002-01-01", "ph_dc_capit"],
        ], ev=_RUNNER_EVENTS["dotcom"]),
        "ai": pack(ai.index, ai.values, ev=_RUNNER_EVENTS["ai"]),
        "crwv": pack(list(cw["date"]) + list(tail_dates), list(cw["adjusted_close"]) + list(tail),
                     stress=len(cw), ev=_RUNNER_EVENTS["crwv"]),
    }
    return json.dumps(tracks, separators=(",", ":"))


_RUNNER_HTML = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
:root{--ink:#1d1530;--lav:#b9a3e3;--lav2:#8f74c9;--pink:#ff8fc7;--cyan:#6fe3ff;--paper:#f6f1ff}
*{box-sizing:border-box}html,body{margin:0;background:transparent;font-family:"Lucida Console","Courier New",monospace;color:var(--ink)}
.frame{max-width:960px;margin:0 auto;border:3px solid var(--ink);border-radius:10px;background:#efe6ff;box-shadow:4px 4px 0 var(--ink);overflow:hidden;user-select:none}
.bar{display:flex;align-items:center;gap:6px;padding:5px 8px;background:linear-gradient(90deg,#8f74c9,#ff8fc7 60%,#6fe3ff);border-bottom:3px solid var(--ink);color:#fff;font-weight:bold;text-shadow:1px 1px 0 var(--ink)}
.bar .t{flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font-size:14px}
button{font:inherit;cursor:pointer}
.bar button{font-size:12px;border:2px solid var(--ink);background:var(--paper);color:var(--ink);border-radius:6px;padding:2px 8px;box-shadow:2px 2px 0 var(--ink);text-shadow:none}
.bar button:active,.row button:active{transform:translate(1px,1px);box-shadow:1px 1px 0 var(--ink)}
.stage{position:relative;width:100%;aspect-ratio:800/420;background:#120b24}
canvas{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;image-rendering:pixelated;touch-action:manipulation;cursor:pointer}
.ov{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;padding:14px;background:rgba(18,11,36,.84);color:var(--paper);text-align:center;overflow:auto}
.ov.hide{display:none}.ov h2{margin:0;font-size:22px;color:var(--pink);text-shadow:2px 2px 0 #000}
.ov p{margin:0;max-width:660px;font-size:13px;line-height:1.45}
.tracks{display:flex;gap:10px;flex-wrap:wrap;justify-content:center}
.tracks button{width:230px;text-align:left;font-size:12px;line-height:1.35;background:var(--paper);color:var(--ink);border:2px solid var(--ink);border-radius:8px;padding:8px 10px;box-shadow:3px 3px 0 var(--lav2)}
.tracks button b{display:block;font-size:13px;margin-bottom:4px;color:#5b3fa0}
.tracks button:hover{transform:translate(-1px,-1px);box-shadow:4px 4px 0 var(--pink)}
.row{display:flex;gap:10px;flex-wrap:wrap;justify-content:center}
.row button{font-weight:bold;background:var(--lav);border:2px solid var(--ink);color:var(--ink);border-radius:6px;padding:6px 14px;box-shadow:2px 2px 0 var(--paper)}
.quote{font-style:italic;color:var(--cyan)}.dim{opacity:.75;font-size:12px!important}
.frame:fullscreen{max-width:none;border-radius:0;display:flex;flex-direction:column;background:#120b24}
.frame:fullscreen .stage{flex:1;aspect-ratio:auto}
.panel{max-width:960px;margin:12px auto 0;display:grid;grid-template-columns:2fr 1fr;gap:12px;max-height:420px;overflow:auto;padding:2px 4px 6px}
.panel .col{border:3px solid var(--ink);border-radius:10px;background:var(--paper);box-shadow:4px 4px 0 var(--ink);padding:8px 10px}
.panel h3{margin:0 0 4px;font-size:14px;color:#5b3fa0}.panel h3 span{float:right;color:var(--ink)}
.panel h4{margin:8px 0 4px;font-size:12px;border-bottom:2px dashed var(--lav2);padding-bottom:2px}
.panel .hint{margin:0;font-size:11px;opacity:.75}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:6px}
.card{border:2px solid var(--ink);border-radius:6px;padding:5px 7px;font-size:11px;background:#fff;line-height:1.35}
.card summary{cursor:pointer;font-weight:bold}.card p{margin:5px 0 0}
.card.lock{background:repeating-linear-gradient(45deg,#e4dcf5 0 6px,#d7cbef 6px 12px);color:#6d6387;text-align:center}
.card.lock b{display:block;font-size:14px;letter-spacing:2px}.card.lock small{font-size:10px}
.fresh{box-shadow:0 0 0 2px var(--pink);animation:pulse 1s ease-in-out 3}
@keyframes pulse{50%{box-shadow:0 0 0 4px var(--cyan)}}
.panel em{font-style:normal;font-size:10px;background:var(--pink);color:var(--ink);border:1px solid var(--ink);border-radius:4px;padding:0 4px;margin-left:4px}
.agrid{display:grid;grid-template-columns:1fr;gap:6px}
.badge{border:2px solid var(--ink);border-radius:6px;padding:5px 7px;font-size:11px;background:#e9e4f2;color:#7a7290;display:grid;grid-template-columns:22px 1fr;column-gap:4px}
.badge i{font-style:normal;font-size:18px;grid-row:span 2}.badge b{font-size:12px}.badge small{grid-column:2}
.badge.on{background:#fff6d8;color:var(--ink)}.badge.on i{color:#e0a800}
@media (max-width:640px){.panel{grid-template-columns:1fr}}
</style></head><body>
<div class="frame" id="fr">
<div class="bar"><span class="t" id="ttl"></span><button id="snd"></button><button id="fs"></button><button id="rst"></button></div>
<div class="stage"><canvas id="cv" width="800" height="420"></canvas>
<div class="ov" id="start"><h2 id="sTitle"></h2><p id="sSub"></p><div class="tracks" id="tracks"></div><p class="dim" id="sHint"></p></div>
<div class="ov hide" id="over"><h2 id="oTitle"></h2><p id="oSum"></p><p id="oCause"></p><p class="dim" id="oInfo"></p><p class="dim" id="oPhase"></p><p id="oBest" style="color:#ffd36f;font-weight:bold"></p><p class="quote" id="oCom"></p>
<div class="row"><button id="retry"></button><button id="change"></button></div></div>
</div></div>
<div class="panel" id="panel"></div>
<script>
const D=__DATA__,L=__I18N__,LOC="__LOCALE__",SPR="data:image/png;base64,__SPRITE__";
const $=i=>document.getElementById(i);
const tx=(k,o)=>{let s=L[k]||k;if(o)for(const p in o)s=s.split('%'+p+'%').join(o[p]);return s};
const cv=$('cv'),cx=cv.getContext('2d');
const W=800,H=420,GT=120,GB=385,PX=10,PLX=170,START=100000,CW=49,CH=64;
const img=new Image();img.src=SPR;
const NF=new Intl.NumberFormat(LOC,{maximumFractionDigits:0}),PR=new Intl.PluralRules(LOC);const fmt=v=>(v<0?'-':'')+'$'+NF.format(Math.abs(v));
const LAB={};for(const k in D)for(const e of D[k].ev||[])if(e[2])LAB[e[0]]=e[2];const labelOf=id=>LAB[id]||tx('ev_'+id+'_label');
const dayWord=n=>tx('days_'+(PR.select(n)==='one'?'one':PR.select(n)==='few'?'few':'many'));
let sound=true,AC=null,T=null,S=null,ents=[],state='menu',last=0,trackKey=null,toast=null,menuT=0;
function beep(f,d,type){if(!sound)return;try{AC=AC||new(window.AudioContext||window.webkitAudioContext)();const o=AC.createOscillator(),g=AC.createGain();o.type=type||'square';o.frequency.value=f;g.gain.setValueAtTime(.05,AC.currentTime);g.gain.exponentialRampToValueAtTime(.0001,AC.currentTime+d);o.connect(g);g.connect(AC.destination);o.start();o.stop(AC.currentTime+d)}catch(e){}}
function labels(){$('ttl').textContent='★ '+tx('title');$('snd').textContent=sound?'♪ '+tx('sound_on'):'✕ '+tx('sound_off');$('fs').textContent='⛶ '+tx('fullscreen');$('rst').textContent='↺ '+tx('reset');
$('sTitle').textContent=tx('title');$('sSub').textContent=tx('sub');$('sHint').textContent=tx('hint');$('retry').textContent=tx('retry');$('change').textContent=tx('change');
const box=$('tracks');box.innerHTML='';for(const k of ['dotcom','ai','crwv','endless']){const b=document.createElement('button');const h=document.createElement('b');h.textContent=tx('track_'+k);b.appendChild(h);b.appendChild(document.createTextNode(tx('track_'+k+'_desc')));b.onclick=()=>start(k);box.appendChild(b)}}
// Endless Market: chart generated on the fly. Phases cycle Rally > Overheat > Correction > Rebound;
// every 60 trading days volatility (and run speed, see update) steps up. Log-price is mean-reverting and
// reflected inside fixed bounds, so the ground never leaves the screen.
const EPH=[['ph_rally',.004,.012,50,90],['ph_overheat',.007,.02,25,40],['ph_corr',-.01,.026,25,45],['ph_rebound',.005,.018,30,50]];
const BK='alphaRunnerBestDays';let BEST=0;try{BEST=+localStorage.getItem(BK)||0}catch(e){}
const bestText=n=>tx('best',{n,dw:tx(PR.select(n)==='one'?'best_day_one':'best_day_many')});
function prepEndless(){const ev=[];for(const k in D)for(const e of D[k].ev||[])ev.push({id:e[0],idx:-1,used:false});
T={k:'endless',endless:true,ev,lastEv:null,v:[100],d:[tx('day_n',{n:0})],lv:[0],pk:[100],phk:['ph_rally'],ph:null,stress:-1,lo:-1.25,hi:1.25,n:1,pi:0,left:70,r:0};extend(200);return T}
function extend(upTo){while(T.n<=upTo){if(--T.left<=0){T.pi=(T.pi+1)%4;const q=EPH[T.pi];T.left=q[3]+Math.random()*(q[4]-q[3])}
const p=EPH[T.pi],i=T.n,lvl=Math.min(2.5,1+.12*Math.floor(i/60)),z=(Math.random()+Math.random()+Math.random()-1.5)*2,prev=T.lv[i-1];
T.r=.55*T.r+.45*(p[1]-.012*prev+p[2]*lvl*z);let l=prev+T.r;if(l>1.1){l=2.2-l;T.r=-Math.abs(T.r)}if(l<-1.1){l=-2.2-l;T.r=Math.abs(T.r)}
const v=100*Math.exp(l);T.lv.push(l);T.v.push(v);T.pk.push(Math.max(T.pk[i-1],v));T.phk.push(p[0]);T.d.push(tx('day_n',{n:i}));T.n++}}
function prep(k){const t=D[k],lv=t.v.map(Math.log);let lo=Math.min(...lv),hi=Math.max(...lv);const pad=(hi-lo)*.06+1e-6;const pk=[];let m=0;for(const x of t.v){m=Math.max(m,x);pk.push(m)}
const ev=(t.ev||[]).map(([id,dt])=>({id,idx:dt?t.d.findIndex(x=>x>=dt):-1,used:false}));
return{k,ev,lastEv:null,v:t.v,d:t.d,ph:t.ph||null,stress:t.stress==null?-1:t.stress,lv,lo:lo-pad,hi:hi+pad,pk,n:t.v.length}}
function gy(day){const n=T.n;day=Math.max(0,Math.min(n-1,day));const i=Math.floor(day),f=day-i,a=T.lv[i],b=T.lv[Math.min(n-1,i+1)];return GB-((a+(b-a)*f)-T.lo)/(T.hi-T.lo)*(GB-GT)}
function phaseKey(i){if(T.endless)return T.phk[i];if(T.stress>=0&&i>=T.stress)return'ph_stress';if(T.ph){let k=T.ph[0][1];for(const p of T.ph)if(T.d[i]>=p[0])k=p[1];return k}
const dd=T.v[i]/T.pk[i]-1,tr20=T.v[i]/T.v[Math.max(0,i-20)]-1;if(dd>-.03)return'ph_high';if(dd>-.12)return tr20>=0?'ph_pump':'ph_corr';if(dd>-.35)return'ph_corr';return'ph_crash'}
function trend(i){return T.v[Math.min(T.n-1,i+12)]/T.v[Math.max(0,i-12)]-1}
function show(id,on){$(id).classList.toggle('hide',!on)}
function start(k){trackKey=k;T=k==='endless'?prepEndless():prep(k);S={bestStart:k==='endless'?BEST:0,nbDone:0,nbFlash:0,day:0,y:gy(0),vy:0,cap:START,lev:0,shield:0,anim:0,cause:null,phase:phaseKey(0),dead:0,next:26,coyote:0,jb:0,ground:true,flash:0};ents=[];toast=null;state='run';show('start',0);show('over',0);beep(660,.08);beep(990,.1);try{window.focus()}catch(e){}}
function menu(){state='menu';T=null;show('over',0);show('start',1)}
function say(s,c){toast={s,c:c||'#fff',t:1.4}}
function spawn(){const d=S.next;if(d>=T.n-4){S.next=1e9;return}
const fall=Math.max(0,Math.min(1,-trend(Math.floor(d))*4));
const gap=fall>.3?24+Math.random()*10:27+Math.random()*24;
// Real events: a dated event is forced near its real date; between them, events already in the past
// (or undated track risks) alternate, so every sign is a real event of this track.
const anchor=T.ev.find(e=>!e.used&&e.idx>=d-10&&e.idx<d+gap);
if(anchor||Math.random()<.42+fall*.45+(S.lev>0?.1:0)){let type;if(anchor){anchor.used=true;type=anchor.id}
else{let pool=T.ev.filter(e=>e.idx<0||e.idx<=d);if(!pool.length)pool=[T.ev[0]];if(pool.length>1)pool=pool.filter(e=>e.id!==T.lastEv);type=pool[Math.floor(Math.random()*pool.length)].id}
T.lastEv=type;ents.push({k:'o',type,day:d})}
if(Math.random()<.7){const r=Math.random();let type=r<.45?'div':r<.7?'gpu':r<.85?'lev':'shield';if(type==='shield'&&S.shield)type='div';ents.push({k:'b',type,day:d+gap/2,up:Math.random()<.5?85:24})}
S.next=d+gap}
cx.font='bold 9px monospace';
function box(e){const x=e.day*PX-(S.day*PX-PLX),g=gy(e.day);if(e.k==='b'){const y=g-e.up;return{x:x-11,y:y-11,w:22,h:22}}
const w=e.w||(cx.font='bold 9px monospace',e.w=cx.measureText(labelOf(e.type)).width+10);return{x:x-w/2,y:g-38,w,h:38}}
function hit(a,b){return a.x<b.x+b.w&&a.x+a.w>b.x&&a.y<b.y+b.h&&a.y+a.h>b.y}
function die(c){S.cause=c;state='dying';S.vy=-520;S.dead=0;beep(140,.35,'sawtooth');beep(70,.5,'square')}
function gameOver(win){state='over';if(win&&!T.endless)award('win_'+T.k);const days=Math.floor(S.day),pct=(S.cap/START-1)*100,p=(pct>=0?'+':'')+pct.toFixed(1)+'%';
$('oTitle').textContent=tx(win?'win_title':'over_title');$('oSum').textContent=tx('summary',{days,dword:dayWord(days),capital:fmt(S.cap),pct:p});
const ck=S.cause==='bankrupt'?'cause_bankrupt':'ev_'+S.cause;
$('oCause').textContent=win?tx('win_line'):tx('cause_line',{cause:tx(ck+'_name')});$('oInfo').textContent=win?'':tx(ck+'_info');
$('oPhase').textContent=tx('phase_line',{phase:tx(S.phase)});
let bl='';if(T.endless){const nb=days>BEST;if(nb){BEST=days;try{localStorage.setItem(BK,String(days))}catch(e){}}bl=bestText(BEST)+(nb?'  ★ '+tx('new_best'):'')}$('oBest').textContent=bl;
const c=S.cause==='bankrupt'?'c_bankrupt':win?(pct>=0?'c_win_gain':'c_win_loss'):pct>=0?'c_gain':pct>-40?'c_small':'c_big';
$('oCom').textContent='«'+tx(c)+'» '+tx('sign');show('over',1);if(win){beep(880,.12);setTimeout(()=>beep(1320,.2),120)}}
function update(dt){menuT+=dt;if(toast&&(toast.t-=dt)<=0)toast=null;if(!S)return;
if(state==='dying'){S.dead+=dt;S.vy+=1900*dt;S.y+=S.vy*dt;if(S.dead>1.1)gameOver(false);return}
if(state!=='run')return;
if(T.endless)extend(S.day+150);
const spd=(T.endless?30*Math.min(2,1+.06*Math.floor(S.day/60)):30+8*S.day/T.n)*(S.lev>0?1.35:1),prev=S.day;S.day=Math.min(T.n-1,S.day+spd*dt);
for(let i=Math.floor(prev)+1;i<=Math.floor(S.day);i++)S.cap*=1+(T.v[i]/T.v[i-1]-1)*(S.lev>0?2:1);
if(S.lev>0)S.lev=Math.max(0,S.lev-dt);if(S.flash>0)S.flash-=dt;S.phase=phaseKey(Math.floor(S.day));
if(S.nbFlash>0)S.nbFlash-=dt;if(S.bestStart>0&&!S.nbDone&&S.day>S.bestStart){S.nbDone=1;S.nbFlash=1.8;beep(988,.1);setTimeout(()=>beep(1319,.18),90)}
const g=gy(S.day);S.vy+=2100*dt;S.y+=S.vy*dt;if(S.y>=g){S.y=g;S.vy=0;S.coyote=.1;S.ground=true}else{S.ground=false;S.coyote-=dt}
if(S.jb>0){S.jb-=dt;if(S.coyote>0){S.vy=-770;S.coyote=0;S.jb=0;S.ground=false;beep(520,.09);setTimeout(()=>beep(780,.07),50)}}
S.anim+=dt*spd/2.6;while(S.next<S.day+92)spawn();
const pb={x:PLX-13,y:S.y-50,w:26,h:47};
for(const e of ents){if(e.dead)continue;const b=box(e);if(b.x+b.w<-60){e.dead=1;continue}if(!hit(pb,b))continue;e.dead=1;
if(e.k==='o'){if(!T.endless){unlockEv(e.type);award('first');if(DIARY.size>=10)award('historian')}if(S.shield){S.shield=0;S.flash=.5;say(tx('t_block'),'#6fe3ff');beep(300,.15,'triangle')}else{die(e.type);return}}
else{const m=S.lev>0?2:1;if(e.type==='div'){S.cap+=1000*m;say(tx('t_div',{v:fmt(1000*m)}),'#5dff9c');beep(1046,.07)}
else if(e.type==='gpu'){S.cap+=2500*m;say(tx('t_gpu',{v:fmt(2500*m)}),'#5dff9c');beep(1318,.08)}
else if(e.type==='lev'){S.lev=8;say(tx('t_lev'),'#ff8fc7');beep(440,.1,'sawtooth');beep(880,.12,'sawtooth')}
else{S.shield=1;say(tx('t_shield'),'#6fe3ff');beep(784,.12,'triangle')}}}
ents=ents.filter(e=>!e.dead);
if(S.cap<START*.1&&!T.endless&&S.lev>0)award('burned');
if(S.cap<START*.1){die('bankrupt');return}
if(S.day>=T.n-1)gameOver(true)}
function bg(off){const gr=cx.createLinearGradient(0,0,0,H);gr.addColorStop(0,'#160c33');gr.addColorStop(.62,'#3b2370');gr.addColorStop(1,'#ff8fc7');cx.fillStyle=gr;cx.fillRect(0,0,W,H);
cx.fillStyle='#ffd36f';cx.beginPath();cx.arc(640,150,46,0,7);cx.fill();cx.fillStyle='#3b2370';for(let i=0;i<5;i++)cx.fillRect(590,140+i*10,100,3+i);
cx.strokeStyle='rgba(255,255,255,.07)';cx.lineWidth=1;const o=(off*.3)%40;for(let x=-o;x<W;x+=40){cx.beginPath();cx.moveTo(x,0);cx.lineTo(x,H);cx.stroke()}for(let y=40;y<H;y+=40){cx.beginPath();cx.moveTo(0,y);cx.lineTo(W,y);cx.stroke()}}
function drawEnt(e){const b=box(e),cx2=b.x+b.w/2;
if(e.k==='o'){{const col=T.k==='dotcom'?'#ff8a3d':T.k==='ai'?'#ff3355':'#ffd23d';cx.fillStyle='#1d1530';cx.fillRect(cx2-2,b.y+14,4,b.h-14);cx.fillStyle=col;cx.fillRect(b.x,b.y,b.w,16);cx.strokeStyle='#1d1530';cx.lineWidth=2;cx.strokeRect(b.x,b.y,b.w,16);
cx.fillStyle='#1d1530';cx.textAlign='center';cx.textBaseline='middle';cx.font='bold 9px monospace';cx.fillText(labelOf(e.type),cx2,b.y+8.5)}return}
const bob=Math.sin(menuT*6+e.day)*2,y=b.y+11+bob;cx.textAlign='center';cx.textBaseline='middle';cx.lineWidth=2;cx.strokeStyle='#1d1530';
if(e.type==='div'){cx.fillStyle='#3ddc84';cx.beginPath();cx.arc(cx2,y,10,0,7);cx.fill();cx.stroke();cx.fillStyle='#0b3d22';cx.font='bold 13px monospace';cx.fillText('$',cx2,y+1)}
else if(e.type==='gpu'){cx.fillStyle='#1d6b45';cx.fillRect(cx2-11,y-9,22,18);cx.strokeRect(cx2-11,y-9,22,18);cx.fillStyle='#9dffc8';for(let i=-8;i<=8;i+=4){cx.fillRect(cx2+i-1,y-12,2,3);cx.fillRect(cx2+i-1,y+9,2,3)}cx.font='bold 7px monospace';cx.fillText('GPU',cx2,y+1)}
else if(e.type==='lev'){cx.fillStyle='#ff8fc7';cx.fillRect(cx2-12,y-10,24,20);cx.strokeRect(cx2-12,y-10,24,20);cx.fillStyle='#1d1530';cx.font='bold 11px monospace';cx.fillText('2x',cx2,y+1)}
else{cx.fillStyle='#6fe3ff';cx.beginPath();cx.moveTo(cx2,y-11);cx.lineTo(cx2+10,y-6);cx.lineTo(cx2+8,y+5);cx.lineTo(cx2,y+11);cx.lineTo(cx2-8,y+5);cx.lineTo(cx2-10,y-6);cx.closePath();cx.fill();cx.stroke();cx.fillStyle='#1d1530';cx.font='bold 7px monospace';cx.fillText('SMA',cx2,y+1)}}
function sprite(f,x,y,s){if(img.complete&&img.naturalWidth){cx.imageSmoothingEnabled=false;cx.drawImage(img,f*CW,0,CW,CH,Math.round(x-CW*s/2),Math.round(y-CH*s+2),CW*s,CH*s)}}
function hud(){cx.fillStyle='rgba(18,11,36,.78)';cx.fillRect(0,0,W,46);cx.textBaseline='middle';cx.textAlign='left';cx.font='bold 13px monospace';
const days=Math.floor(S.day);cx.fillStyle='#f6f1ff';cx.fillText(tx('days')+' '+days,10,14);
cx.fillStyle=S.cap>=START?'#5dff9c':'#ff6b86';cx.fillText(tx('capital')+' '+fmt(S.cap),130,14);
cx.fillStyle=S.lev>0?'#ff8fc7':'#f6f1ff';cx.fillText((S.lev>0?'2x':'1x'),390,14);
cx.fillStyle=S.shield?'#6fe3ff':'#8f84a8';cx.fillText(tx('shield')+' ['+S.shield+'/1]',440,14);
if(T.endless){cx.fillStyle='#ffd36f';cx.fillText(bestText(Math.max(BEST,days)),590,14)}
cx.font='bold 11px monospace';cx.fillStyle='#ffd36f';cx.fillText(T.d[days]+'  ▸ '+tx(S.phase),10,33);
cx.fillStyle='rgba(255,255,255,.15)';cx.fillRect(0,44,W,2);cx.fillStyle='#ff8fc7';cx.fillRect(0,44,W*(T.endless?(S.day%60)/60:S.day/(T.n-1)),2)}
function draw(){if(!T){bg(menuT*60);sprite(Math.floor(menuT*8)%4,400,380,1.6);return}
const camX=S.day*PX-PLX;bg(camX);
if(T.stress>=0){const sx=T.stress*PX-camX;if(sx<W){cx.fillStyle='rgba(255,51,85,.13)';cx.fillRect(Math.max(0,sx),46,W,H)}}
const d0=Math.max(0,Math.floor(camX/PX)-1),d1=Math.min(T.n-1,Math.ceil((camX+W)/PX)+1);
cx.beginPath();cx.moveTo(d0*PX-camX,H);for(let i=d0;i<=d1;i++)cx.lineTo(i*PX-camX,gy(i));cx.lineTo(d1*PX-camX,H);cx.closePath();cx.fillStyle='rgba(18,11,36,.88)';cx.fill();
cx.lineWidth=4;cx.lineCap='round';for(let i=d0;i<d1;i++){cx.strokeStyle=T.v[i+1]>=T.v[i]?'#5dff9c':'#ff4d6d';cx.beginPath();cx.moveTo(i*PX-camX,gy(i));cx.lineTo((i+1)*PX-camX,gy(i+1));cx.stroke()}
for(const e of ents)drawEnt(e);
if(T.endless&&S.bestStart>0){const fx=S.bestStart*PX-camX;if(fx>-60&&fx<W+60){const fy=gy(S.bestStart),lab=tx('flag',{n:S.bestStart});
cx.strokeStyle='rgba(255,211,111,.85)';cx.lineWidth=2;cx.setLineDash([4,4]);cx.beginPath();cx.moveTo(fx,48);cx.lineTo(fx,fy);cx.stroke();cx.setLineDash([]);
cx.fillStyle='#1d1530';cx.fillRect(fx-1,fy-48,4,48);cx.font='bold 10px monospace';const lw=Math.ceil(cx.measureText(lab).width)+10;
cx.fillStyle='#ffd36f';cx.fillRect(fx+3,fy-48,lw,16);cx.strokeStyle='#1d1530';cx.lineWidth=2;cx.strokeRect(fx+3,fy-48,lw,16);
cx.fillStyle='#1d1530';cx.textAlign='left';cx.textBaseline='middle';cx.fillText(lab,fx+8,fy-40)}}
const f=state==='dying'||state==='over'?5:!S.ground?4:Math.floor(S.anim)%4;
if(S.lev>0){cx.fillStyle='rgba(255,143,199,.25)';cx.beginPath();cx.arc(PLX,S.y-32,40,0,7);cx.fill()}
if(S.shield){cx.strokeStyle='rgba(111,227,255,.9)';cx.lineWidth=2;cx.beginPath();cx.arc(PLX,S.y-32,36,0,7);cx.stroke()}
if(!(S.flash>0&&Math.floor(S.flash*20)%2))sprite(f,PLX,S.y,1);
hud();
if(S.nbFlash>0&&Math.floor(S.nbFlash*8)%2===0){const s=tx('new_best').toUpperCase();cx.textAlign='center';cx.textBaseline='middle';cx.font='bold 32px monospace';cx.fillStyle='#1d1530';cx.fillText(s,W/2+3,H/2-37);cx.fillStyle='#ffd36f';cx.fillText(s,W/2,H/2-40)}
if(toast){cx.globalAlpha=Math.min(1,toast.t*2);cx.textAlign='center';cx.font='bold 16px monospace';cx.fillStyle='#1d1530';cx.fillText(toast.s,PLX+2,S.y-92);cx.fillStyle=toast.c;cx.fillText(toast.s,PLX,S.y-94);cx.globalAlpha=1}}
function loop(ts){const dt=Math.min(.05,((ts-last)/1000)||0);last=ts;update(dt);draw();requestAnimationFrame(loop)}
function jump(){if(state==='run')S.jb=.13}
addEventListener('keydown',e=>{if(e.code==='Space'||e.code==='ArrowUp'||e.code==='KeyW'){e.preventDefault();jump()}});
cv.addEventListener('pointerdown',e=>{e.preventDefault();jump()});
$('snd').onclick=()=>{sound=!sound;labels()};
$('fs').onclick=()=>{const el=$('fr');if(document.fullscreenElement)document.exitFullscreen();else if(el.requestFullscreen)el.requestFullscreen().catch(()=>{})};
$('rst').onclick=menu;$('retry').onclick=()=>start(trackKey);$('change').onclick=menu;
// Crash Diary + achievements: localStorage only, re-rendered in place right after a collision.
const DK='alphaRunnerDiary',AK='alphaRunnerAch',SECS=['dotcom','ai','crwv'],ACHS=['first','burned','win_dotcom','win_ai','win_crwv','historian'];
const loadSet=k=>{try{return new Set(JSON.parse(localStorage.getItem(k)||'[]'))}catch(e){return new Set()}};
const saveSet=(k,s)=>{try{localStorage.setItem(k,JSON.stringify([...s]))}catch(e){}};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const STORY_IDS=new Set(SECS.flatMap(k=>(D[k].ev||[]).map(e=>e[0])));
let DIARY=new Set([...loadSet(DK)].filter(id=>STORY_IDS.has(id))),ACH=loadSet(AK);const FRESH=new Set(),OPEN=new Set();
function unlockEv(id){if(!STORY_IDS.has(id)||DIARY.has(id))return;DIARY.add(id);FRESH.add(id);saveSet(DK,DIARY);renderPanel()}
function award(a){if(ACH.has(a))return;ACH.add(a);FRESH.add('a:'+a);saveSet(AK,ACH);say('★ '+tx('ach_'+a+'_name'),'#ffd36f');renderPanel()}
function renderPanel(){const nb=' <em>'+esc(tx('new_badge'))+'</em>';
let h='<div class="col"><h3>'+esc(tx('diary_title'))+' <span>'+DIARY.size+'/'+STORY_IDS.size+'</span></h3><p class="hint">'+esc(tx('diary_hint'))+'</p>';
for(const k of SECS){h+='<h4>'+esc(tx('sec_'+k))+'</h4><div class="grid">';
for(const e of D[k].ev||[]){const id=e[0];
h+=DIARY.has(id)?'<details class="card'+(FRESH.has(id)?' fresh':'')+'" data-id="'+id+'"'+(OPEN.has(id)?' open':'')+'><summary>'+esc(tx('ev_'+id+'_name'))+(FRESH.has(id)?nb:'')+'</summary><p>'+esc(tx('ev_'+id+'_story'))+'</p></details>'
:'<div class="card lock"><b>???</b><small>'+esc(tx('sec_'+k))+'</small></div>'}
h+='</div>'}
h+='</div><div class="col"><h3>'+esc(tx('ach_title'))+' <span>'+ACH.size+'/'+ACHS.length+'</span></h3><div class="agrid">';
for(const a of ACHS){const on=ACH.has(a),f=FRESH.has('a:'+a);h+='<div class="badge'+(on?' on':'')+(f?' fresh':'')+'"><i>'+(on?'★':'☆')+'</i><b>'+esc(tx('ach_'+a+'_name'))+(f?nb:'')+'</b><small>'+esc(tx('ach_'+a+'_desc'))+'</small></div>'}
const p=$('panel');p.innerHTML=h+'</div></div>';
p.querySelectorAll('details').forEach(d=>d.addEventListener('toggle',()=>{d.open?OPEN.add(d.dataset.id):OPEN.delete(d.dataset.id)}))}
renderPanel();
labels();requestAnimationFrame(loop);
</script></body></html>"""


def _render_runner_tab() -> None:
    import json

    import streamlit.components.v1 as components

    texts = {k: t(f"runner.js.{k}") for k in _RUNNER_JS_KEYS}
    page = (
        _RUNNER_HTML.replace("__DATA__", _runner_tracks_json())
        .replace("__I18N__", json.dumps(texts, ensure_ascii=False).replace("</", "<\\/"))
        .replace("__LOCALE__", "ru-RU" if t.lang == "ru" else "en-US")
        .replace("__SPRITE__", _RUNNER_SPRITE_B64)
    )
    with window("ai-runner", t("runner.title")):
        st.caption(t("runner.caption"))
        components.html(page, height=1000, scrolling=False)  # game ~550 px + diary panel (own scroll, max 420 px)


tab_contagion, tab_cluster, tab_news, tab_bubble, tab_domino, tab_analog, tab_runner, tab_rule = st.tabs([
    t("tab.contagion"),
    t("tab.cluster"),
    t("tab.news"),
    t("tab.bubble"),
    t("tab.domino"),
    t("tab.analog"),
    t("tab.runner"),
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
        st.session_state.setdefault("sim_interacted", False)

        def _mark_sim_interacted() -> None:
            # Until the visitor touches the simulator, the sidebar mascot just greets them.
            st.session_state["sim_interacted"] = True

        c_sel, c_sev, c_damp = st.columns([2, 1, 1])
        with c_sel:
            selected_name = st.selectbox(t("contagion.company"), comp_names, index=default_idx, key="ctl_company", on_change=_mark_sim_interacted)
        with c_sev:
            shock_pct = st.slider(t("contagion.shock"), min_value=25, max_value=100, value=100, step=5, key="ctl_shock", on_change=_mark_sim_interacted)
        with c_damp:
            damping = st.slider(t("contagion.damping"), min_value=0.15, max_value=0.60, value=0.35, step=0.05, key="ctl_damping", on_change=_mark_sim_interacted)

        c_filter, c_sent = st.columns([2.3, 1.5])
        with c_filter:
            evidence_filter = st.radio(
                t("contagion.filter"),
                ["primary", "tier1"],
                index=1,
                format_func=lambda option: t(f"contagion.filter.{option}"),
                key="ctl_evidence",
                on_change=_mark_sim_interacted,
            )
        with c_sent:
            apply_news = st.toggle(t("contagion.apply_news"), value=True, key="ctl_news", on_change=_mark_sim_interacted)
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

            st.caption(t("contagion.cards.legend"))
            card_cols = st.columns(min(5, len(impact_df.head(5))))
            for card, (_, row) in zip(card_cols, impact_df.head(5).iterrows()):
                quant_raw, news_raw = row["scenario_drawdown_quant_pct"], row["scenario_drawdown_news_adj_pct"]
                ticker_raw = row.get("ticker")
                no_stock = pd.isna(quant_raw) or pd.isna(ticker_raw) or not str(ticker_raw).strip()
                quant_dd = float(quant_raw) if pd.notna(quant_raw) else np.nan
                news_dd = float(news_raw) if pd.notna(news_raw) else np.nan
                channel_vals = [row["equity_writedown_usd"], row["revenue_backlog_at_risk_usd"], row["guarantee_spv_call_usd"]]
                money_cells = ["—" if pd.isna(v) or float(v) == 0 else format_money(v) for v in channel_vals]
                undisclosed_note = (
                    f'<p class="ca-card__meta">{html.escape(t("contagion.card.undisclosed"))}</p>'
                    if all(c == "—" for c in money_cells) else ""
                )
                if no_stock:
                    dd_html = (
                        f'<div class="ca-card__dd"><span>{html.escape(t("contagion.card.drawdown"))}</span>'
                        f'<b>{html.escape(t("contagion.card.recent_ipo_stock") if ticker_raw == RECENT_IPO_LABEL else t("contagion.card.private_stock"))}</b></div>'
                    )
                else:
                    dd_html = (
                        f'<div class="ca-card__dd"><span>{html.escape(t("contagion.card.drawdown"))}</span><b>{quant_dd:.1f}%</b></div>'
                        + (f'<small class="ca-card__meta">{html.escape(t("contagion.card.drawdown_delta", delta=news_dd - quant_dd, news=news_dd))}</small>'
                           if pd.notna(news_dd) else "")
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
                    as_of = str(row.get("fiscal_date_ending", "") or "").strip()[:10]
                    source_line = t(
                        "contagion.card.cushion" if as_of else "contagion.card.cushion_nodate",
                        cash=_usd_short(cash_v) if pd.notna(cash_v) else "—",
                        ebitda=_usd_short(ebitda_v) if pd.notna(ebitda_v) else "—",
                        date=as_of,
                    )
                with card:
                    st.html(
                        '<div class="ca-card">'
                        f'<p class="ca-card__head">{html.escape(str(row["company_name"]))} <code>{html.escape(ticker_label(row["ticker"]))}</code></p>'
                        f'<p class="ca-card__meta">{html.escape(t("contagion.card.meta", hop=int(row["hops"]), quant=row["contagion_score_quant"], news=row["contagion_score_news_adj"]))}</p>'
                        "<dl>"
                        f'<dt>{html.escape(t("contagion.card.equity"))}</dt><dd>{html.escape(money_cells[0])}</dd>'
                        f'<dt>{html.escape(t("contagion.card.backlog"))}</dt><dd>{html.escape(money_cells[1])}</dd>'
                        f'<dt>{html.escape(t("contagion.card.guarantee"))}</dt><dd>{html.escape(money_cells[2])}</dd>'
                        "</dl>"
                        + undisclosed_note
                        + '<dl>'
                        f'<dt>{html.escape(t("contagion.card.total_debt"))}</dt><dd>{html.escape(total_debt)}</dd>'
                        "</dl>"
                        + (f'<p class="ca-card__meta">{html.escape(source_line)}</p>' if source_line else "")
                        +
                        f'<p class="ca-card__seg">{html.escape(_segment_text(row))}</p>'
                        + dd_html
                        + "</div>"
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
            disp["affected_business_segments"] = impact_df.apply(_segment_text, axis=1)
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
# TAB: AI RUNNER (client-side canvas mini-game over real price paths)
# ===========================================================================
with tab_runner:
    _render_runner_tab()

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
                _load_news_cached.clear()
                with st.spinner(t("news.scanning")):
                    result = run_daily_update()
                if result.get("feeds_ok", 0) == 0:
                    st.warning(t("news.rss_failed"))
                else:
                    _load_news_cached.clear()
                    st.session_state["_news_scan_msg"] = t("news.updated_n", run=result["last_run_almaty"], n=result.get("new_items", 0))
                    st.rerun()
            if msg := st.session_state.pop("_news_scan_msg", None):
                st.success(msg)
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
            if url.startswith(("http://", "https://")):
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
if not st.session_state.get("sim_interacted", False):
    # First visit: calm sprite + plain greeting; the reactive mood starts after any simulator change.
    _mood, _line = "chill", t("mascot.monitor.line.welcome")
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
