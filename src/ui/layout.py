"""Streamlit building blocks of the Y2K retro-desktop interface.

Every decorative element is plain HTML placed *before* the interactive widgets
inside a keyed ``st.container``; widgets are never wrapped in custom HTML, so
sliders, Plotly charts and buttons keep Streamlit's own event wiring.

Keys follow fixed prefixes that ``theme.css`` styles:
``ca-win-*`` windows, ``ca-call-<kind>-*`` callouts, ``ca-statusbar``, ``ca-lang``.
"""
from __future__ import annotations

import html
import math
import numbers
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import streamlit as st

from src.i18n import DEFAULT_LANG, LANGS, Translator, normalize_lang
from src.ui.charts import register_plotly_theme
from src.ui.palette import GOOGLE_FONTS_URL, css_root_block

_CSS_PATH = Path(__file__).with_name("theme.css")
_LANG_STATE = "ca_lang"
_LANG_PREV = "_ca_lang_prev"


@lru_cache(maxsize=1)
def _theme_css() -> str:
    return f"@import url('{GOOGLE_FONTS_URL}');\n{css_root_block()}\n{_CSS_PATH.read_text(encoding='utf-8')}"


def inject_theme() -> None:
    """Tokens + design-system CSS, and the matching Plotly template."""
    st.html(f"<style>{_theme_css()}</style>")
    register_plotly_theme()


# --- Language ----------------------------------------------------------------

def init_language() -> str:
    """Resolve the UI language from session state or ``?lang=`` and keep the URL in sync."""
    current = st.session_state.get(_LANG_STATE)
    if current not in LANGS:  # first visit, or the segmented control was deselected
        fallback = st.session_state.get(_LANG_PREV) or st.query_params.get("lang", DEFAULT_LANG)
        current = normalize_lang(fallback)
        st.session_state[_LANG_STATE] = current
    st.session_state[_LANG_PREV] = current
    if st.query_params.get("lang") != current:
        st.query_params["lang"] = current
    return current


def localize_price_status(t: Translator, raw: str) -> str:
    """Translate the price-source sentence produced by ``src.live_data`` (display only)."""
    text = str(raw or "")
    if m := re.match(r"Offline CSV snapshot \(reproducible, through (.+)\)$", text):
        return t("status.price.offline", date=m.group(1))
    if m := re.match(r"Live Yahoo Finance \(refreshed (.+), through (.+)\)$", text):
        return t("status.price.live", refreshed=m.group(1), date=m.group(2))
    if m := re.match(r"Offline fallback \(live fetch unavailable: .*; snapshot through (.+)\)$", text):
        return t("status.price.fallback", date=m.group(1))
    return text


def status_bar(t: Translator, *, price_status: str, news_run: str) -> None:
    """Top portal strip: brand, data status, version/sources and the RU | EN switch."""
    esc = html.escape
    cells = [
        (t("status.prices"), localize_price_status(t, price_status)),
        (t("status.news"), news_run),
        (t("status.version"), "v3.0"),
        (t("status.sources"), t("status.sources_value")),
    ]
    cell_html = "".join(
        f'<span class="ca-status__cell" title="{esc(key)}: {esc(val)}">'
        f'<span class="ca-status__key">{esc(key)}</span><span class="ca-status__val">{esc(val)}</span></span>'
        for key, val in cells
    )
    with st.container(key="ca-statusbar", horizontal=True, vertical_alignment="center"):
        st.html(f'<div class="ca-status"><span class="ca-status__brand">Circular Alpha</span>{cell_html}</div>')
        with st.container(key="ca-lang", width="content"):
            st.segmented_control(
                t("status.lang_label"),
                options=list(LANGS)[::-1],  # RU first, as in "RU | EN"
                format_func=str.upper,
                key=_LANG_STATE,
                label_visibility="collapsed",
            )


# --- Windows, callouts, badges --------------------------------------------------

def _titlebar(title: str, strong: bool = False) -> str:
    modifier = " ca-titlebar--strong" if strong else ""
    return (
        f'<div class="ca-titlebar{modifier}">'
        f'<h2 class="ca-titlebar__title">{html.escape(title)}</h2>'
        '<span class="ca-titlebar__ctrls" aria-hidden="true"><span>—</span><span>□</span><span>×</span></span>'
        "</div>"
    )


@contextmanager
def window(key: str, title: str, *, strong: bool = False) -> Iterator[None]:
    """A retro OS window: lavender title bar with — □ ×, then the body widgets."""
    with st.container(key=f"ca-win-{key}"):
        st.html(_titlebar(title, strong))
        yield


def callout(key: str, body_md: str, *, kind: str = "note", label: str | None = None) -> None:
    """Bordered note. kind: note (plain language), assume (assumption / caveat), risk."""
    badge_html = f'<span class="ca-badge ca-badge--{_BADGE_FOR_KIND.get(kind, "info")}">{html.escape(label)}</span> ' if label else ""
    with st.container(key=f"ca-call-{kind}-{key}"):
        st.markdown(badge_html + body_md, unsafe_allow_html=True)


_BADGE_FOR_KIND = {"note": "info", "assume": "assume", "risk": "risk"}


def badge(text: str, level: str = "info") -> str:
    """Inline badge HTML. level: ok, info, assume, warn, risk."""
    return f'<span class="ca-badge ca-badge--{level}">{html.escape(text)}</span>'


def legend(title: str, items: Iterable[tuple[str, str]], *, lines: bool = False) -> None:
    """Swatch legend. items: (swatch modifier, label). Modifiers are CSS classes, not colours."""
    parts = [f'<span class="ca-legend__title">{html.escape(title)}</span>']
    for modifier, label in items:
        classes = "ca-sw ca-sw--line" if lines else "ca-sw"
        classes += "".join(f" ca-sw--{m}" for m in modifier.split())
        parts.append(f'<span class="ca-legend__item"><span class="{classes}"></span>{html.escape(label)}</span>')
    st.html(f'<div class="ca-legend">{"".join(parts)}</div>')


# --- Tables ---------------------------------------------------------------------

def _fmt_cell(value) -> tuple[str, bool]:
    """(text, is_numeric). Values are already rounded by the models; up to six
    decimals are shown and only trailing zeros are trimmed, so no figure changes."""
    if value is None:
        return "—", False
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)), False
    if isinstance(value, numbers.Integral):
        return str(int(value)), True
    if isinstance(value, numbers.Real):
        if math.isnan(float(value)):
            return "—", True
        text = f"{float(value):.6f}".rstrip("0").rstrip(".")
        return ("0" if text in ("-0", "") else text), True
    if isinstance(value, float) or value is pd.NaT:
        return "—", False
    return str(value), False


def table(df: pd.DataFrame, *, max_height: int | None = None) -> None:
    """Mono, tabular-figure HTML table with a sticky header (display only)."""
    head = "".join(
        f'<th class="{"ca-num" if pd.api.types.is_numeric_dtype(df[c]) else ""}">{html.escape(str(c))}</th>'
        for c in df.columns
    )
    rows = []
    for record in df.itertuples(index=False, name=None):
        cells = []
        for value in record:
            text, numeric = _fmt_cell(value)
            css = "ca-num" if numeric else ("ca-txt ca-long" if len(text) > 70 else "ca-txt")
            cells.append(f'<td class="{css}">{html.escape(text)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    style = f' style="max-height:{int(max_height)}px"' if max_height else ""
    st.html(
        f'<div class="ca-table-wrap"{style}><table class="ca-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )
