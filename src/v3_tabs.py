"""Rendering for the three v3 tabs (Bubble Radar, Domino & S&P 500, 2000–2002 Analog).

Kept out of ``app.py`` so the existing tabs and Alpha-chan hooks stay untouched;
``app.py`` only calls ``render_*(t)`` inside the new tab containers. Every number
shown is computed here from ``data/raw`` / the research pack, or read from a
source-cited constant whose source is printed in a caption.

Presentation only: every user-facing string comes from ``locales/strings.json``
through the translator ``t`` and every colour from ``src/ui/palette.py``. The
models live in ``src/bubble_monitor.py``, ``src/macro_contagion.py``,
``src/historical_analog.py`` and ``src/credit_signals.py``.
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import load_all_prices, load_companies, load_financials, load_relationships
from src import bubble_monitor as bm
from src import credit_signals as cs
from src import historical_analog as ha
from src import macro_contagion as mc
from src.extended_data import (
    CORE_TICKERS,
    all_statuses,
    equal_weight_index,
    equal_weight_volume,
    fred_series_bps,
    load_fred,
    load_long_panel,
    wide,
)
from src.i18n import Translator
from src.ui.charts import cached_figure, show_chart
from src.ui.layout import badge, callout, table, window
from src.ui.palette import COLORS, SEQUENTIAL_SCALE

C = COLORS
# Traffic-light status -> badge level of the design system.
LIGHT_LEVEL = {"RED": "risk", "AMBER": "warn", "GREEN": "ok", "N/A": "info"}

CITES = {
    "psy": "Phillips, Shi & Yu (2015), *International Economic Review* 56(4), 1043–1078",
    "gsy": "Greenwood, Shleifer & You (2019), *Journal of Financial Economics* 131(1), 20–43",
    "gz": "Gilchrist & Zakrajšek (2012), *American Economic Review* 102(4), 1692–1720",
    "or": "Ofek & Richardson (2003), *Journal of Finance* 58(3), 1113–1137",
    "aot": "Acemoglu, Ozdaglar & Tahbaz-Salehi (2015), *American Economic Review* 105(2), 564–608",
    "dr": "Battiston et al. (2012), *Scientific Reports* 2, 541",
    "dy": "Diebold & Yilmaz (2014), *Journal of Econometrics* 182(1), 119–134",
    "bglp": "Billio, Getmansky, Lo & Pelizzon (2012), *Journal of Financial Economics* 104(3), 535–559",
}


# ---------------------------------------------------------------------------
# Cached data & heavy computations
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _panels():
    core, s1 = load_long_panel("volumes_core")
    if core.empty:
        # Offline fallback: legacy per-ticker CSV snapshot (prices only, no volume).
        legacy = load_all_prices()
        if not legacy.empty:
            core = legacy[["date", "ticker", "adjusted_close"]].assign(volume=np.nan)
            core["date"] = pd.to_datetime(core["date"])
    spill, s2 = load_long_panel("spillover_tiers")
    dot, s3 = load_long_panel("dotcom")
    fred, s4 = load_fred()
    return core, spill, dot, fred, [s1, s2, s3, s4]


@st.cache_data(show_spinner=False)
def _pack():
    return cs.load_research_pack_safe()


@st.cache_data(show_spinner=False)
def _cv(n_obs: int, min_window: int, n_sims: int):
    return bm.simulate_bsadf_critical_values(n_obs, min_window=min_window, n_sims=n_sims)


@st.cache_data(show_spinner=False)
def _calibration():
    _, _, dot, _, _ = _panels()
    if dot.empty:
        return None
    ix = dot[dot["ticker"] == "^IXIC"].set_index("date")
    return bm.calibrate_on_dotcom(ix["adjusted_close"], ix["adjusted_close"] * ix["volume"])


@st.cache_data(show_spinner=False)
def _rolling_tci(tier_key: str, window: int, p: int, H: int):
    R = _tier_returns(tier_key)
    return mc.rolling_tci(R, p=p, H=H, window=window, step=5)


@st.cache_data(show_spinner=False)
def _wide_core() -> pd.DataFrame:
    core, _, _, _, _ = _panels()
    return wide(core)


@st.cache_data(show_spinner=False)
def _wide_all() -> pd.DataFrame:
    _, spill, _, _, _ = _panels()
    return pd.concat([_wide_core(), wide(spill)], axis=1)


@st.cache_data(show_spinner=False)
def _tier_returns(tier_key: str) -> pd.DataFrame:
    tiers = mc.TIERS_CORE if tier_key == "core" else mc.TIERS_EXTENDED
    return mc.tier_returns(_wide_all(), tiers)


@st.cache_data(show_spinner=False)
def _log_returns() -> pd.DataFrame:
    return np.log(_wide_all()).diff()


@st.cache_data(show_spinner=False)
def _index_weights(target: str):
    lr = _log_returns()
    w_est = mc.implied_effective_weights(lr, target, mc.AI_IN_SPX)
    return w_est, mc.downside_spill_beta(lr, target, w_est)


@st.cache_data(show_spinner=False)
def _diebold_yilmaz(tier_key: str, p: int, H: int, window: int):
    return mc.diebold_yilmaz(_tier_returns(tier_key), p=p, H=H, window=window)


@st.cache_data(show_spinner=False)
def _exuberance(which: str, n_sims: int):
    """BSADF/GSADF test of the AI core, SPY or the 1998–2003 Nasdaq (^IXIC)."""
    if which == "ixic":
        _, _, dot, _, _ = _panels()
        price = dot[dot["ticker"] == "^IXIC"].set_index("date")["adjusted_close"]
    else:
        pw, ai, _, _ = _ai_core()
        price = ai if which == "ai" else pw["SPY"].dropna()
    return bm.run_exuberance_test(price, cv=_cv(len(price), bm.psy_min_window(len(price)), n_sims))


@st.cache_data(show_spinner=False)
def _ai_core():
    core, _, _, fred, _ = _panels()
    pw = _wide_core()
    dv = wide(core.assign(dv=core["adjusted_close"] * core["volume"]), "dv")
    ai = equal_weight_index(pw, CORE_TICKERS)
    aidv = equal_weight_volume(dv, CORE_TICKERS).reindex(ai.index)
    return pw, ai, aidv, fred_series_bps(fred)


# ---------------------------------------------------------------------------
# Small presentation helpers
# ---------------------------------------------------------------------------
def _pick(t: Translator, en: str, ru: str) -> str:
    """Bilingual text that ships inside the model modules' data (e.g. scenario names)."""
    return ru if t.lang == "ru" else en


def _missing_banner(t: Translator, statuses, where: str) -> bool:
    missing = [s for s in statuses if not s.ok]
    for i, s in enumerate(missing):
        callout(f"{where}-missing-{i}", t("v3.common.missing", message=s.message), kind="risk", label=t("badge.data"))
    return bool(missing)


def _fmt_pct(x: float) -> str:
    return f"{x:+.1f}%" if np.isfinite(x) else "n/a"


def _yes_no(t: Translator, flag) -> str:
    return t("common.yes") if bool(flag) else t("common.no")


def _status_caption(t: Translator, statuses) -> None:
    ok = " · ".join(s.message for s in statuses if s.ok)
    if ok:
        st.caption(t("v3.common.data_status", ok=ok))


def _hbar_layout(fig, height: int, **extra) -> None:
    fig.update_layout(height=height, yaxis={"categoryorder": "total ascending"}, yaxis_title="", **extra)


# ---------------------------------------------------------------------------
# Figure builders: memoised on their inputs, so a rerun that changes nothing
# here (e.g. the shock slider of tab 1) skips Plotly's figure construction.
# ---------------------------------------------------------------------------
@cached_figure()
def _fig_crash(zdf: pd.DataFrame, attr_col: str, colors: dict, date_label: str, yaxis: str):
    fig = px.line(zdf, x="date", y="z", color=attr_col, color_discrete_map=colors, labels={"date": date_label})
    fig.update_traces(line_width=1.5)
    fig.update_traces(selector={"name": "Sₜ"}, line_width=3)
    fig.update_layout(height=380, hovermode="x unified", yaxis_title=yaxis, xaxis_title="", margin_t=56)
    return fig


@cached_figure()
def _fig_bsadf(tb: pd.DataFrame, episodes: pd.DataFrame, name95: str, name90: str, yaxis: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tb["date"], y=tb["bsadf"], name="BSADFₜ", line=dict(color=C["accent"], width=2)))
    fig.add_trace(go.Scatter(x=tb["date"], y=tb["cv95"], name=name95, line=dict(color=C["risk"], dash="dash")))
    fig.add_trace(go.Scatter(x=tb["date"], y=tb["cv90"], name=name90, line=dict(color=C["rule"], dash="dot")))
    for _, epi in episodes.iterrows():
        fig.add_vrect(x0=epi["start"], x1=epi["end"], fillcolor=C["risk"], opacity=0.12, line_width=0)
    fig.update_layout(height=380, hovermode="x unified", xaxis_title="", yaxis_title=yaxis, margin_t=56)
    return fig


@cached_figure(title_wrap=48)
def _fig_tenor(tc: pd.DataFrame, juli: str, hyperscalers: str, yaxis: str, title: str):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=tc["tenor"], y=tc["juli_bps"], name=juli, mode="lines+markers", line=dict(color=C["rule-strong"])))
    fig.add_trace(go.Scatter(x=tc["tenor"], y=tc["hyperscaler_bps"], name=hyperscalers,
                             mode="lines+markers+text", text=[f"+{p:.1f}" for p in tc["premium_bps"]],
                             textposition="top center", textfont=dict(color=C["accent"]), line=dict(color=C["accent"])))
    fig.update_layout(height=360, yaxis_title=yaxis, title=title, yaxis_range=[50, float(tc["hyperscaler_bps"].max()) + 25])
    return fig


@cached_figure(title_wrap=48)
def _fig_bonds(b: pd.DataFrame, type_col: str, xaxis: str, title: str):
    fig = px.bar(b, y="issuer", x="$bn", color=type_col, orientation="h",
                 color_discrete_sequence=[C["accent"], C["rule"], C["risk"]],
                 labels={"issuer": "", "$bn": xaxis}, title=title)
    _hbar_layout(fig, 360)
    return fig


@cached_figure(title_wrap=48)
def _fig_debtrank(top10: pd.DataFrame, buffer_col: str, title: str):
    fig = px.bar(top10, x="debtrank", y="company", orientation="h", color=buffer_col,
                 color_discrete_sequence=[C["accent"], C["rule"], C["risk"]],
                 labels={"debtrank": "DebtRank", "company": ""}, title=title)
    _hbar_layout(fig, 400, xaxis_tickformat=".0%")
    return fig


@cached_figure()
def _fig_shock(sim: pd.DataFrame, title: str):
    fig = px.bar(sim, x="h_final", y="company", orientation="h", color_discrete_sequence=[C["risk"]],
                 labels={"h_final": "h(T)", "company": ""}, title=title)
    _hbar_layout(fig, 320, xaxis_range=[0, 1])
    return fig


@cached_figure(title_wrap=48)
def _fig_dy_matrix(matrix: pd.DataFrame, title: str):
    fig = px.imshow(matrix.round(1), text_auto=True, aspect="auto", color_continuous_scale=SEQUENTIAL_SCALE, title=title)
    fig.update_layout(height=440)
    return fig


@cached_figure(title_wrap=48)
def _fig_dy_net(sm: pd.DataFrame, role_col: str, giver: str, taker: str, xaxis: str, title: str):
    fig = px.bar(sm, x="net", y="tier", orientation="h", color=role_col,
                 color_discrete_map={giver: C["risk"], taker: C["accent"]},
                 labels={"net": xaxis, "tier": ""}, title=title)
    fig.update_layout(height=440, yaxis_title="", legend_title="")
    return fig


@cached_figure()
def _fig_tci(roll: pd.DataFrame, title: str):
    fig = px.line(roll.reset_index(), x="index", y="TCI", color_discrete_sequence=[C["accent"]], title=title)
    fig.update_layout(height=320, xaxis_title="", yaxis_title="TCI (%)")
    return fig


@cached_figure()
def _fig_scenarios(rdf: pd.DataFrame, target: str, direct: str, spill: str, spx_label: str, yaxis: str):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=rdf["scenario"], y=rdf["direct_pct"], name=direct, marker_color=C["accent"]))
    fig.add_trace(go.Bar(x=rdf["scenario"], y=rdf["spill_pct"], name=spill, marker_color=C["rule"]))
    fig.add_hline(y=ha.DOTCOM_BENCHMARKS["spx_dd_pct"].value, line_dash="dash", line_color=C["risk"],
                  annotation_text=spx_label, annotation_font_color=C["risk"])
    fig.update_layout(barmode="relative", height=380, yaxis_title=yaxis,
                      title=f"{target}: S1 {rdf['total_pct'][0]:.1f}% · S2 {rdf['total_pct'][1]:.1f}% · S3 {rdf['total_pct'][2]:.1f}%")
    return fig


@cached_figure()
def _fig_paths(paths: pd.DataFrame, series_col: str, labels: dict, title: str):
    fig = px.line(paths, x="days_from_peak", y="index", color=series_col, color_discrete_sequence=[C["risk"], C["accent"]],
                  hover_data=["date"], labels=labels, title=title)
    fig.add_vline(x=0, line_dash="dot", line_color=C["muted"])
    fig.update_layout(height=400)
    return fig


# ---------------------------------------------------------------------------
# Tab A — Bubble Radar & Triggers
# ---------------------------------------------------------------------------
def render_bubble_tab(t: Translator) -> dict:
    verdict_box = st.container()   # filled at the end, once every metric below is computed
    core, _, dot, fred, statuses = _panels()

    with window("bubble-setup", t("v3.bubble.setup.window")):
        callout("bubble-question", t("v3.bubble.question"), kind="note", label=t("badge.question"))
        if _missing_banner(t, statuses[:1], "bubble") and core.empty:
            return {}
        c1, c2, c3 = st.columns(3)
        with c1:
            series_choice = st.radio(
                t("v3.bubble.setup.series"), ["ai", "spy"], horizontal=True, key="v3_series",
                format_func=lambda k: t(f"v3.bubble.setup.series.{k}"),
            )
        with c2:
            n_sims = st.select_slider(t("v3.bubble.setup.sims"), options=[100, 200, 400], value=200, key="v3_sims")
        with c3:
            st.caption(t("v3.bubble.setup.caption"))

    pw, ai, aidv, hy = _ai_core()
    pack, pack_msg = _pack()
    price = ai if series_choice == "ai" else pw["SPY"].dropna()
    w0 = bm.psy_min_window(len(price))
    cv = _cv(len(price), w0, n_sims)
    ex = _exuberance(series_choice, n_sims)
    last = ex.table.iloc[-1]

    # ---- crash score
    calib = _calibration()
    feats = bm.gsy_features(ai, aidv, hy if not hy.empty else None, pw.get("SPY"))
    with window("bubble-crash", t("v3.bubble.crash.window")):
        wc = st.columns(4)
        labels = [("z_vol", t("v3.bubble.crash.w_vol")), ("z_turn", t("v3.bubble.crash.w_turn")),
                  ("z_acc", t("v3.bubble.crash.w_acc")), ("z_cred", t("v3.bubble.crash.w_cred"))]
        weights = {k: wc[i].slider(lab, 0.0, 1.0, bm.DEFAULT_WEIGHTS[k], 0.05, key=f"v3w_{k}") for i, (k, lab) in enumerate(labels)}
        risk = bm.crash_risk_table(feats, calib, weights) if calib else None

        k1, k2, k3, k4 = st.columns(4)
        if risk is not None and risk["score"].notna().any():
            rlast = risk.dropna(subset=["score"]).iloc[-1]
            k1.metric(t("v3.bubble.crash.score"), f"{rlast['score']:+.2f} σ")
            k2.metric(t("v3.bubble.crash.index"), f"{100 * rlast['p_crash']:.0f}%", help=t("v3.bubble.crash.index_help"))
            k3.metric(t("v3.bubble.crash.odds"), f"×{rlast['odds_mult']:.2f}")
            k4.metric(t("v3.bubble.crash.runup"),
                      f"{100 * rlast['runup_2y']:.0f}% / {100 * rlast.get('runup_2y_net', np.nan):.0f}%",
                      t("v3.bubble.crash.runup_delta"), delta_color="off")
            zcols = [c for c in ["z_vol", "z_turn", "z_acc", "z_cred"] if c in risk.columns]
            attr_col = t("v3.bubble.crash.attribute")
            zdf = risk[zcols + ["score"]].dropna(subset=["score"]).reset_index().melt(id_vars="date", var_name=attr_col, value_name="z")
            names = {"z_vol": t("v3.bubble.crash.z_vol"), "z_turn": t("v3.bubble.crash.z_turn"),
                     "z_acc": t("v3.bubble.crash.z_acc"), "z_cred": t("v3.bubble.crash.z_cred"), "score": "Sₜ"}
            zdf[attr_col] = zdf[attr_col].map(names)
            colors = {names["z_vol"]: C["rule"], names["z_turn"]: C["warn"], names["z_acc"]: C["rule-strong"],
                      names["z_cred"]: C["risk"], "Sₜ": C["accent"]}
            show_chart(_fig_crash(zdf, attr_col, colors, t("common.date"), t("v3.bubble.crash.yaxis")), key="v3_chart_crash")
            direction = t("v3.common.below") if rlast["runup_2y"] < bm.GSY_RUNUP else t("v3.common.above")
            callout("bubble-crash-meaning", t(
                "v3.bubble.crash.meaning",
                p=100 * rlast["p_crash"], rate=calib.positive_rate, odds=rlast["odds_mult"],
                runup=100 * rlast["runup_2y"], direction=direction,
            ), kind="note", label=t("badge.plain"))
            if not hy.empty:
                st.caption(t(
                    "v3.bubble.crash.calib",
                    theta0=calib.theta0, theta1=calib.theta1, n=calib.n_obs, start=calib.sample_start, end=calib.sample_end,
                    rate=calib.positive_rate, attrs=", ".join(calib.attributes_used),
                    note=calib.note if t.lang == "en" else t("v3.bubble.crash.calib_note"),
                    hy=hy.iloc[-1], gsy=CITES["gsy"], gz=CITES["gz"],
                ))
        else:
            callout("bubble-crash-short", t("v3.bubble.crash.short"), kind="assume", label=t("badge.empty"))

    # ---- BSADF chart
    with window("bubble-bsadf", t("v3.bubble.bsadf.window")):
        e1, e2, e3 = st.columns(3)
        e1.metric("BSADFₜ", f"{last['bsadf']:.2f}", t("v3.bubble.bsadf.cv95", cv=last["cv95"]), delta_color="off")
        e2.metric("GSADF", f"{ex.gsadf:.2f}", t("v3.bubble.bsadf.cv95", cv=ex.gsadf_cv95), delta_color="off")
        e3.metric(t("v3.bubble.bsadf.regime"), t("v3.bubble.bsadf.explosive") if last["explosive"] else t("v3.bubble.bsadf.calm"))
        tb = ex.table.dropna(subset=["bsadf"]).reset_index()
        show_chart(_fig_bsadf(tb, ex.episodes, t("v3.bubble.bsadf.cv95_line"), t("v3.bubble.bsadf.cv90_line"),
                              t("v3.bubble.bsadf.yaxis")), key="v3_chart_bsadf")
        above = bool(last["bsadf"] > last["cv95"])
        callout("bubble-bsadf-meaning", t(
            "v3.bubble.bsadf.meaning_above" if above else "v3.bubble.bsadf.meaning_below",
            bsadf=last["bsadf"], cv=last["cv95"],
        ), kind="note", label=t("badge.plain"))
        epi_txt = "; ".join(f"{e.start.date()} – {e.end.date()} ({e.days} {t('v3.common.days_short')})" for e in ex.episodes.itertuples()) or t("v3.common.none")
        st.caption(t("v3.bubble.bsadf.caption", episodes=epi_txt, sims=cv["n_sims"], length=len(price),
                     window=ex.min_window, psy=CITES["psy"]))

    # ---- trigger checklist
    credit = cs.current_credit_inputs(pack)
    ai_ex = ex if series_choice == "ai" else _exuberance("ai", n_sims)
    ai_last = ai_ex.table.iloc[-1]
    trig = bm.trigger_checklist(credit, ai_last["bsadf"], ai_last["cv95"], cs.supply_friction_flags())
    reds = int((trig["status"] == "RED").sum())
    ambers = int((trig["status"] == "AMBER").sum())
    sw = bm.switch_off_status(credit["hy_hpc_spread_bps"], ai_last["bsadf"], ai_last["cv90"])
    with window("bubble-triggers", t("v3.bubble.trig.window")):
        trigger_names = trig["trigger_ru"] if t.lang == "ru" else trig["trigger_en"]
        show = pd.DataFrame({
            t("v3.bubble.trig.col.status"): [t.value("light", s) for s in trig["status"]],
            t("v3.bubble.trig.col.trigger"): trigger_names,
            t("v3.bubble.trig.col.current"): trig["current"],
            t("v3.bubble.trig.col.rule"): trig["rule"],
            t("v3.bubble.trig.col.source"): trig["source"],
        })
        table(show)
        lit = trig[trig["status"].isin(["RED", "AMBER"])]
        if not lit.empty:
            chg = t("v3.common.bps_delta", v=credit["hy_hpc_spread_bps"] - cs.HY_HPC_BASELINE_BPS)
            lines = []
            for r in lit.itertuples():
                name = r.trigger_ru if t.lang == "ru" else r.trigger_en
                story = t(f"v3.trigger.story.{r.key}", cur=r.current, chg=chg)
                lines.append(f"- {badge(t.value('light', r.status), LIGHT_LEVEL.get(r.status, 'info'))} **{html.escape(name)}:** {story}")
            callout("bubble-lit", t("v3.bubble.trig.lit") + "\n\n" + "\n".join(lines), kind="note", label=t("badge.plain"))
        s1, s2, s3 = st.columns(3)
        s1.metric(t("v3.bubble.trig.reds"), f"{reds} / 5")
        s2.metric(t("v3.bubble.trig.rule"), t("v3.bubble.trig.rule_off") if sw["switch_off"] else t("v3.bubble.trig.rule_on"))
        s3.metric(t("v3.bubble.trig.hy"), t("v3.common.bps", v=credit["hy_hpc_spread_bps"]),
                  t("v3.bubble.trig.hy_delta", d=credit["hy_hpc_spread_bps"] - cs.HY_HPC_BASELINE_BPS, base=cs.HY_HPC_BASELINE_BPS),
                  delta_color="inverse")
        callout("bubble-switch", t(
            "v3.bubble.trig.switch",
            credit=_yes_no(t, sw["credit_normalised"]), equity=_yes_no(t, sw["equity_normalised"]),
        ), kind="assume", label=t("badge.rule"))
        st.caption(t("v3.bubble.trig.caption", pack=pack_msg, cite=CITES["or"]))

    # ---- tenor curve & bond matrix (pack)
    if pack is not None:
        with window("bubble-credit", t("v3.bubble.credit.window")):
            cl, cr_ = st.columns(2)
            with cl:
                show_chart(_fig_tenor(pack.tenor_curve, t("v3.bubble.credit.juli"), t("v3.bubble.credit.hyperscalers"),
                                      t("v3.bubble.credit.yaxis"), t("v3.bubble.credit.tenor_title")), key="v3_chart_tenor")
            with cr_:
                type_col = t("v3.bubble.credit.type")
                b = pack.bond_matrix.melt(id_vars="issuer", value_vars=["direct_ig_bn", "dc_ig_bn", "dc_hy_bn"], var_name=type_col, value_name="$bn")
                b[type_col] = b[type_col].map({"direct_ig_bn": t("v3.bubble.credit.direct_ig"), "dc_ig_bn": t("v3.bubble.credit.dc_ig"),
                                               "dc_hy_bn": t("v3.bubble.credit.dc_hy")})
                show_chart(_fig_bonds(b, type_col, t("v3.bubble.credit.xaxis"),
                                      t("v3.bubble.credit.debt_title", total=pack.bond_matrix["total_bn"].sum())), key="v3_chart_bonds")
            st.caption(t("v3.bubble.credit.caption", source=cs.JPM_OCT29,
                         premium=cs.SNAPSHOT["hyperscaler_10y_basis_end2025_bps"].value))

    with window("bubble-method", t("v3.common.method_window")):
        with st.expander(t("v3.common.method")):
            st.markdown(t("v3.bubble.method", psy=CITES["psy"], gsy=CITES["gsy"], gz=CITES["gz"], cite_or=CITES["or"]))
        _status_caption(t, statuses)

    with verdict_box:
        equity_hot = bool(ai_last["bsadf"] > ai_last["cv95"])
        hedge_on = not sw["switch_off"]
        with window("bubble-verdict", t("v3.bubble.verdict.window"), strong=True):
            body = "\n\n".join([
                t("v3.bubble.verdict.status_hot" if equity_hot else "v3.bubble.verdict.status_calm",
                  bsadf=ai_last["bsadf"], cv=ai_last["cv95"])
                + " " + t("v3.bubble.verdict.credit", reds=reds, ambers=ambers)
                + " " + t("v3.bubble.verdict.hedge_on" if hedge_on else "v3.bubble.verdict.hedge_off"),
                t("v3.bubble.verdict.why", crwv=credit["crwv_2031_spread_bps"]),
                t("v3.bubble.verdict.roadmap"),
            ])
            callout("bubble-verdict-text", body, kind="risk" if hedge_on else "note", label=t("v3.bubble.verdict.badge"))

    out = {"bubble_radar": {"red_triggers": reds, "bsadf_ai_core": round(float(ai_last["bsadf"]), 2), "cv95": round(float(ai_last["cv95"]), 2),
                            "hedge_rule_on": not sw["switch_off"]}}
    if risk is not None and risk["score"].notna().any():
        out["bubble_radar"].update({"stress_score": round(float(rlast["score"]), 2), "crash_risk_index_pct": round(100 * float(rlast["p_crash"]), 1), "odds_multiplier": round(float(rlast["odds_mult"]), 2)})
    st.session_state["v3_triggers"] = trig
    return out


# ---------------------------------------------------------------------------
# Tab B — Domino & S&P 500 forecast
# ---------------------------------------------------------------------------
def render_domino_tab(t: Translator) -> dict:
    core, spill, _, _, statuses = _panels()
    with window("domino-intro", t("v3.domino.window")):
        callout("domino-why", t("v3.domino.intro"), kind="note", label=t("badge.question"))
        _missing_banner(t, statuses[:2], "domino")
    comp, rel, fin = load_companies(), load_relationships(), load_financials()

    # ---- DebtRank
    with window("domino-debtrank", t("v3.domino.dr.window")):
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            conf = st.toggle(t("v3.domino.dr.confirmed"), value=False, key="v3_conf")
        with a2:
            lgd_rev = st.slider(t("v3.domino.dr.lgd"), 0.0, 1.0, mc.DEFAULT_LGD["revenue"], 0.05, key="v3_lgd")
        with a3:
            pass_through = st.toggle(t("v3.domino.dr.pass_through"), value=False, key="v3_pt", help=t("v3.domino.dr.pass_through_help"))
        with a4:
            dd_unit = st.slider(t("v3.domino.dr.dd_unit"), 10, 100, 50, 5, key="v3_ddu")
        net = mc.build_exposure_network(comp, rel, fin, confirmed_only=conf, lgd={"revenue": lgd_rev}, no_buffer_mode="pass_through" if pass_through else "block")
        scores = mc.debtrank_scores(net)
        cl, cr_ = st.columns([1.1, 1])
        with cl:
            buffer_col = t("v3.domino.dr.buffer")
            top10 = scores.head(10).assign(**{buffer_col: scores.head(10)["buffer_basis"].map(lambda v: t.value("buffer", v))})
            show_chart(_fig_debtrank(top10, buffer_col, t("v3.domino.dr.chart_title")), key="v3_chart_debtrank")
        with cr_:
            names = dict(zip(comp["company_name"], comp["company_id"]))
            default = [n for n in ["CoreWeave, Inc.", "Anthropic PBC"] if n in names]
            picked = st.multiselect(t("v3.domino.dr.picked"), list(names), default=default, key="v3_pick")
            sev = st.slider(t("v3.domino.dr.severity"), 0.1, 1.0, 1.0, 0.1, key="v3_sev")
            sim = mc.shock_simulation(net, {names[n]: sev for n in picked})
            sim = sim[sim["h_final"] > 0]
            show_chart(_fig_shock(sim, t("v3.domino.dr.sim_title")), key="v3_chart_shock")
        st.caption(t("v3.domino.dr.caption", links=len(net.used_links), undisclosed=net.undisclosed_links,
                     lgd=lgd_rev, dr=CITES["dr"], aot=CITES["aot"]))
        callout("domino-anthropic", t("v3.domino.dr.anthropic"), kind="assume", label=t("badge.assumption"))
        top_dr = scores.iloc[0]
        hit = sim[sim["h0"] == 0].sort_values("h_final", ascending=False)
        hit_txt = ", ".join(f"{r.company} ({r.h_final:.0%})" for r in hit.head(4).itertuples()) or t("v3.domino.dr.no_one")
        callout("domino-dr-meaning", t("v3.domino.dr.meaning", top=top_dr["company"],
                                       picked=", ".join(picked) or t("v3.domino.dr.nobody"), hit=hit_txt),
                kind="note", label=t("badge.plain"))
        with st.expander(t("v3.domino.dr.links")):
            st.dataframe(net.used_links, width="stretch", hide_index=True)

    # ---- Diebold-Yilmaz
    with window("domino-dy", t("v3.domino.dy.window")):
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            tier_key = st.radio(t("v3.domino.dy.system"), ["core", "ext"], key="v3_sys",
                                format_func=lambda k: t(f"v3.domino.dy.system.{k}"))
        with d2:
            p = st.select_slider(t("v3.domino.dy.lags"), [1, 2, 3], 2, key="v3_p")
        with d3:
            H = st.select_slider(t("v3.domino.dy.horizon"), [5, 10, 20], 10, key="v3_H")
        with d4:
            win = st.select_slider(t("v3.domino.dy.window_days"), [126, 252, 378], 252, key="v3_win")
        R = _tier_returns(tier_key)
        dy = _diebold_yilmaz(tier_key, p, H, win)
        h1, h2 = st.columns([1.15, 1])
        with h1:
            show_chart(_fig_dy_matrix(dy["matrix"], t("v3.domino.dy.matrix_title", tci=dy["tci"])), key="v3_chart_dy_matrix")
        with h2:
            sm = dy["summary"].sort_values("net")
            role_col = t("v3.domino.dy.role")
            giver, taker = t("v3.domino.dy.transmitter"), t("v3.domino.dy.receiver")
            sm = sm.assign(**{role_col: np.where(sm["net"] > 0, giver, taker)})
            show_chart(_fig_dy_net(sm, role_col, giver, taker, t("v3.domino.dy.net_axis"), t("v3.domino.dy.net_title")),
                       key="v3_chart_dy_net")
        trans = dy["summary"].sort_values("net", ascending=False)
        givers = ", ".join(trans.loc[trans["net"] > 0, "tier"]) or "—"
        callout("domino-dy-meaning", t("v3.domino.dy.meaning", tci=dy["tci"], givers=givers), kind="note", label=t("badge.plain"))
        roll = _rolling_tci(tier_key, win, p, H)
        show_chart(_fig_tci(roll, t("v3.domino.dy.roll_title")), key="v3_chart_tci")
        st.caption(t("v3.domino.dy.caption", p=p, H=H, start=str(dy["start"].date()), end=str(dy["end"].date()),
                     n=dy["n_obs"], dy=CITES["dy"], bglp=CITES["bglp"]))

    # ---- Scenarios
    lr = _log_returns()
    results = []
    with window("domino-scenarios", t("v3.domino.sc.window")):
        g1, g2 = st.columns([1, 2])
        with g1:
            targets = [x for x in ["SPY", "QQQ", "SOXX"] if x in lr.columns]
            target = st.radio(t("v3.domino.sc.index"), targets, horizontal=True, key="v3_tgt")
            w_est, b_est = _index_weights(target)
            w_df = pd.DataFrame({"ticker": w_est.index, "weight": w_est.round(4).values})
            w_edit = st.data_editor(
                w_df, hide_index=True, width="stretch", key=f"v3_w_{target}",
                column_config={
                    "ticker": st.column_config.TextColumn(t("v3.domino.sc.ticker")),
                    "weight": st.column_config.NumberColumn(t("v3.domino.sc.weight"), min_value=0.0, max_value=1.0, step=0.005, format="%.3f"),
                },
            )
            weights = pd.Series(w_edit["weight"].to_numpy(dtype=float), index=w_edit["ticker"])
            beta = st.slider("β_spill", 0.0, mc.DOTCOM_SPX_NASDAQ_ELASTICITY_CAP, float(round(b_est["beta"], 2)), 0.01, key=f"v3_b_{target}")
            st.caption(t("v3.domino.sc.weights_caption", target=target, beta_raw=b_est["beta_raw"],
                         n=b_est["n_tail_days"], cap=b_est["cap"]))
        with g2:
            tabs = st.tabs([t("v3.domino.sc.tab.S1"), t("v3.domino.sc.tab.S2"), t("v3.domino.sc.tab.S3")])
            for (key, sc), tb in zip(mc.SCENARIOS.items(), tabs):
                with tb:
                    st.markdown(f"**{_pick(t, sc['name_en'], sc['name_ru'])}**")
                    cols = st.columns(4)
                    shocks = {}
                    for i, tier in enumerate(["T1 Neoclouds", "T2 Chipmakers", "T3 Hyperscalers", "Private credit"]):
                        shocks[tier] = cols[i].number_input(t.value("tier", tier), -100.0, 50.0, float(sc["tier_shock_pct"][tier]), 2.5, key=f"v3_{key}_{tier}")
                    sc_live = {**sc, "tier_shock_pct": shocks}
                    fd = mc.firm_scenario_drawdowns(net, sc_live, dd_per_unit_distress=float(dd_unit))
                    res = mc.index_stress_forecast(fd, weights, beta)
                    results.append({"scenario": key, "name": _pick(t, sc["name_en"], sc["name_ru"]), **res})
                    st.caption(t(f"v3.domino.basis.{key}"))
                    shown = fd.copy()
                    if not shown.empty:
                        shown["tier"] = shown["tier"].map(lambda v: t.value("tier", v))
                        shown["buffer_basis"] = shown["buffer_basis"].map(lambda v: t.value("buffer", v))
                    table(t.columns(shown, "v3fd"), max_height=360)
        rdf = pd.DataFrame(results)
        show_chart(_fig_scenarios(
            rdf[["scenario", "direct_pct", "spill_pct", "total_pct"]], target, t("v3.domino.sc.direct"), t("v3.domino.sc.spill"),
            t("v3.domino.sc.spx_line"), t("v3.domino.sc.yaxis", target=target),
        ), key="v3_chart_scenarios")
        t1, t2, t3 = rdf["total_pct"].tolist()
        st.markdown(t("v3.domino.sc.real_world"))
        s1c, s2c, s3c = st.columns(3)
        with s1c:
            callout("domino-s1", t("v3.domino.sc.card.S1", target=target, dd=_fmt_pct(t1)), kind="note", label=t("v3.domino.sc.badge.S1"))
        with s2c:
            callout("domino-s2", t("v3.domino.sc.card.S2", target=target, dd=_fmt_pct(t2)), kind="assume", label=t("v3.domino.sc.badge.S2"))
        with s3c:
            callout("domino-s3", t("v3.domino.sc.card.S3", target=target, dd=_fmt_pct(t3)), kind="risk", label=t("v3.domino.sc.badge.S3"))
        with st.expander(t("v3.common.method")):
            st.markdown(t("v3.domino.method.read"))
            st.markdown(t("v3.domino.method.cites", dr=CITES["dr"], dy=CITES["dy"], bglp=CITES["bglp"], aot=CITES["aot"]))
        _status_caption(t, statuses[:2])
    top = scores.iloc[0]
    return {"domino": {"index": target, "scenario_drawdowns_pct": {r["scenario"]: round(r["total_pct"], 1) for r in results},
                       "tci_pct": round(dy["tci"], 1), "most_central_node": str(top["company"])}}


# ---------------------------------------------------------------------------
# Tab C — 2000–2002 Analog & Playbook
# ---------------------------------------------------------------------------
def render_analog_tab(t: Translator) -> dict:
    core, _, dot, _, statuses = _panels()
    with window("analog-intro", t("v3.analog.window")):
        callout("analog-question", t("v3.analog.question"), kind="note", label=t("badge.question"))
        st.markdown(f"#### {t('v3.analog.movie.title')}")
        st.markdown(t("v3.analog.movie.body"))
        _missing_banner(t, [statuses[0], statuses[2]], "analog")
    pack, _ = _pack()

    if not dot.empty:
        with window("analog-dotcom", t("v3.analog.dotcom.window")):
            m = ha.measured_drawdowns(dot)
            el = ha.spx_nasdaq_elasticity(m)
            mi = m.set_index("ticker")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric(t("v3.analog.dotcom.ixic"), f"{mi.loc['^IXIC', 'drawdown_pct']:.1f}%", t("v3.common.months", n=mi.loc["^IXIC", "months"]), delta_color="off")
            k2.metric(t("v3.analog.dotcom.spx"), f"{mi.loc['^GSPC', 'drawdown_pct']:.1f}%", t("v3.common.months", n=mi.loc["^GSPC", "months"]), delta_color="off")
            k3.metric(t("v3.analog.dotcom.elasticity"), f"{el:.2f}×")
            k4.metric(t("v3.analog.dotcom.ndx"), f"{ha.DOTCOM_BENCHMARKS['ndx_dd_pct'].value:.1f}%")
            pw, ai, _, _ = _ai_core()
            ix = dot[dot["ticker"] == "^IXIC"].set_index("date")["adjusted_close"]
            paths = ha.aligned_paths(ix, ai)
            series_col = t("v3.analog.dotcom.series")
            paths = paths.assign(**{series_col: paths["series"].map(lambda v: t.value("series", v))})
            show_chart(_fig_paths(paths, series_col, {"days_from_peak": t("v3.analog.dotcom.xaxis"),
                                                      "index": t("v3.analog.dotcom.yaxis"), "date": t("common.date")},
                                  t("v3.analog.dotcom.chart_title")), key="v3_chart_analog")
            ex_d = _exuberance("ixic", 200)
            epi = "; ".join(f"{e.start.date()} – {e.end.date()}" for e in ex_d.episodes.itertuples())
            st.caption(t("v3.analog.dotcom.caption",
                         ixic_peak=str(mi.loc["^IXIC", "peak_date"]), spx_peak=str(mi.loc["^GSPC", "peak_date"]),
                         ixic_trough=str(mi.loc["^IXIC", "trough_date"]), spx_trough=str(mi.loc["^GSPC", "trough_date"]),
                         episodes=epi, idx=ha.IDX))

    with window("analog-compare", t("v3.analog.compare.window")):
        comp = pd.DataFrame(ha.STRUCTURAL_COMPARISON, columns=["en", "ru", "1999–2002", "2025–2026", "parallel"])
        comp.insert(0, t("v3.analog.compare.dimension"), comp["ru"] if t.lang == "ru" else comp["en"])
        comp["parallel"] = comp["parallel"].map(lambda v: t.value("parallel", v))
        table(comp.drop(columns=["en", "ru"]).rename(columns={"parallel": t("v3.analog.compare.parallel")}))
        lucent = [ha.DOTCOM_BENCHMARKS[k] for k in ["lucent_customer_financing_bn", "lucent_bad_debt_bn", "lucent_improper_revenue_bn", "lucent_pretax_overstatement_m", "lucent_penalty_m", "clec_bankruptcies"]]
        facts = " · ".join(f"{_pick(t, v.label_en, v.label_ru)}: {v.value:g} {t.value('unit', v.unit)}" for v in lucent)
        st.caption(t("v3.analog.compare.caption", facts=facts, sec=ha.SEC_2004, cite_or=CITES["or"]))

    with window("analog-matrix", t("v3.analog.matrix.window")):
        c1, c2, c3, c4 = st.columns(4)
        costs = ha.CostAssumptions(
            transaction_cost_bps=c1.number_input(t("v3.analog.matrix.tc"), 0.0, 100.0, 10.0, 5.0, key="v3_tc"),
            borrow_fee_gc_pct=c2.number_input(t("v3.analog.matrix.gc"), 0.0, 20.0, 0.5, 0.25, key="v3_gc"),
            borrow_fee_htb_pct=c3.number_input(t("v3.analog.matrix.htb"), 0.0, 100.0, 10.0, 1.0, key="v3_htb"),
            horizon_months=int(c4.number_input(t("v3.analog.matrix.horizon"), 1, 24, 6, 1, key="v3_hz")),
        )
        trig = st.session_state.get("v3_triggers")
        if trig is None:
            pw0, ai0, _, _ = _ai_core()
            ex0 = _exuberance("ai", 200)
            trig = bm.trigger_checklist(cs.current_credit_inputs(pack), ex0.table["bsadf"].iloc[-1], ex0.table["cv95"].iloc[-1], cs.supply_friction_flags())
        pm = ha.positioning_matrix(_wide_core(), pack.bond_matrix if pack else None, trig, costs)
        sides = {k: pm.loc[pm["side"] == k, "ticker"].tolist() for k in ("short", "hedge", "long")}
        avoid_long = pm.loc[pm["bucket"].str.startswith("Avoid as long"), "ticker"].tolist()
        htb_cost = pm.loc[pm["side"] == "short", "cost_over_horizon_pct"]
        htb_txt = f"{htb_cost.iloc[0]:.1f}%" if not htb_cost.empty else "n/a"
        j = lambda xs: ", ".join(xs) if xs else "—"
        callout("analog-playbook", t("v3.analog.matrix.playbook", short=j(sides["short"]), htb=htb_txt, months=costs.horizon_months,
                                     hedge=j(sides["hedge"]), long=j(sides["long"]), avoid=j(avoid_long)),
                kind="note", label=t("v3.analog.matrix.playbook_badge"))
        shown = pm.copy()
        shown["bucket"] = shown["bucket"].map(lambda v: t.value("bucket", v))
        shown["side"] = shown["side"].map(lambda v: t.value("side", v))
        table(t.columns(shown, "v3pm"))
        callout("analog-discipline", t("v3.analog.matrix.discipline"), kind="assume", label=t("badge.assumption"))
        st.caption(t("v3.analog.matrix.caption"))
        if pack is not None:
            with st.expander(t("v3.analog.matrix.blue_wave")):
                st.dataframe(pack.blue_wave_states, width="stretch", hide_index=True)
                st.caption(t("v3.analog.matrix.blue_wave_caption", source=cs.JPM_NOV4))
            with st.expander(t("v3.analog.matrix.literature")):
                st.dataframe(pack.literature, width="stretch", hide_index=True)
    return {"analog_playbook": {"short_avoid": sides["short"], "relative_long": sides["long"]}}
