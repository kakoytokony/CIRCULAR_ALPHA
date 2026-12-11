"""Alpha-chan chat and the floating mascot used by the Streamlit app."""
from __future__ import annotations

import base64
import html
import json
import logging
import time
import re
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path

import requests
import streamlit as st

from src.i18n import Translator


_GEMINI_MODEL = "gemini-3.5-flash-lite"
_REQUEST_TIMEOUT = (3.0, 8.0)
_MAX_HISTORY_ITEMS = 6
_MAX_CONTEXT_CHARS = 2400
_FRIENDLY_API_ERROR = "I’m having trouble reaching Alpha-chan right now. Please try again in a moment."
_LOGGER = logging.getLogger(__name__)


# --- Alpha-chan Monitor (sidebar status window) ------------------------------------
MOODS = ("chill", "analyzing", "worried", "panic")
_MOOD_BADGE = {"chill": "ok", "analyzing": "info", "worried": "warn", "panic": "risk"}
_SPRITE_DIR = Path(__file__).resolve().parents[1] / "assets" / "mascot"


def mascot_mood(shock_pct: float, worst_drawdown_pct: float | None = None, red_triggers: int | None = None) -> str:
    """Display-only mood from the current scenario (no model is changed or re-run).

    The shock slider sets the level (<= 40% chill, <= 60% analyzing, <= 85% worried,
    else panic); a worst modelled drawdown of -15% or deeper, or 3+ red Bubble Radar
    triggers, raises it one step.
    """
    level = 0 if shock_pct <= 40 else 1 if shock_pct <= 60 else 2 if shock_pct <= 85 else 3
    if (worst_drawdown_pct is not None and worst_drawdown_pct <= -15) or (red_triggers or 0) >= 3:
        level = min(level + 1, 3)
    return MOODS[level]


@lru_cache(maxsize=len(MOODS))
def _sprite_uri(mood: str) -> str:
    path = _SPRITE_DIR / f"alpha_{mood}.png"
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def render_status_monitor(t: Translator, mood: str, line: str) -> None:
    """Sidebar window: sprite, status badge and a one-line retro speech bubble."""
    from src.ui.layout import badge, window  # local import: layout imports streamlit theme helpers

    mood = mood if mood in MOODS else "analyzing"
    status = t(f"mascot.monitor.status.{mood}")
    uri = _sprite_uri(mood)
    sprite = (
        f'<img class="ca-monitor__sprite" src="{uri}" alt="{html.escape(t("mascot.monitor.alt", status=status))}">'
        if uri else ""
    )
    with window("monitor", t("mascot.monitor.title")):
        st.html(
            f'<div class="ca-monitor ca-monitor--{mood}" role="status" aria-live="polite">'
            f'<div class="ca-monitor__stage">{sprite}</div>'
            f'<div class="ca-monitor__badge">{badge(status, _MOOD_BADGE[mood])}</div>'
            f'<p class="ca-monitor__bubble">{html.escape(line)}</p>'
            "</div>"
        )


def _clean_key(value: object) -> str:
    return str(value or "").strip().strip('"').strip("'")


def _api_key() -> str:
    """Read the Gemini credential only from the server-side Streamlit secret store."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = ""
    return _clean_key(key)


def _error_message(response: requests.Response) -> str:
    try:
        message = response.json().get("error", {}).get("message", "")
    except (ValueError, AttributeError):
        message = ""
    return " ".join(str(message or response.text or "request failed").split())[:240]


def _error_category(response: requests.Response) -> str:
    try:
        category = response.json().get("error", {}).get("status", "")
    except (ValueError, AttributeError):
        category = ""
    return str(category or f"HTTP_{response.status_code}")[:64]


def _is_russian(text: str) -> bool:
    return any("\u0400" <= char <= "\u04ff" for char in text)


def _trim_context(context_summary: dict) -> str:
    return json.dumps(context_summary or {}, ensure_ascii=False, default=str)[:_MAX_CONTEXT_CHARS]


def _gemini_contents(history: list[dict], user_message: str) -> list[dict]:
    contents: list[dict] = []
    for item in [*history[-_MAX_HISTORY_ITEMS:], {"role": "user", "content": user_message}]:
        text = str(item.get("content", "")).strip()[:1200]
        if not text:
            continue
        role = "model" if item.get("role") in {"assistant", "model"} else "user"
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"][0]["text"] += "\n" + text
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    if not contents or contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": user_message.strip() or "Hello"}]})
    return contents


def _parse_gemini_answer(response: requests.Response) -> str:
    parts = response.json()["candidates"][0]["content"]["parts"]
    answer = "\n".join(
        str(part.get("text", "")).strip()
        for part in parts
        if part.get("thought") is not True and part.get("text")
    ).strip()
    if not answer:
        raise ValueError("Gemini returned no visible answer")
    return answer


def _grounding_sources(response: requests.Response, limit: int = 3) -> list[tuple[str, str]]:
    """(title, uri) pairs from Google Search grounding metadata; [] when search was not used."""
    try:
        chunks = response.json()["candidates"][0].get("groundingMetadata", {}).get("groundingChunks", []) or []
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return []
    sources: list[tuple[str, str]] = []
    for chunk in chunks:
        web = chunk.get("web") or {}
        uri, title = str(web.get("uri", "")), str(web.get("title", "") or web.get("uri", ""))
        if uri.startswith(("http://", "https://")) and uri not in {u for _, u in sources}:
            sources.append((title.replace("[", "(").replace("]", ")")[:60], uri))
        if len(sources) >= limit:
            break
    return sources


def _gemini_request(
    key: str, system: str, contents: list[dict], *, request_id: str, use_search: bool = False
) -> tuple[str, list[tuple[str, str]]]:
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{_GEMINI_MODEL}:generateContent"
    generation_config = {
        "maxOutputTokens": 600,
        "temperature": 0.7,
    }
    payload = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": generation_config,
    }
    if use_search:
        payload["tools"] = [{"google_search": {}}]  # Gemini REST: Google Search grounding
    started = time.perf_counter()
    has_history = len(contents) > 1
    try:
        response = requests.post(endpoint, params={"key": key}, json=payload, timeout=_REQUEST_TIMEOUT)
    except requests.RequestException as error:
        _LOGGER.warning(
            "Gemini request failed: request_id=%s status=transport_error category=%s model=%s duration_ms=%d history=%s exception_type=%s",
            request_id, type(error).__name__, _GEMINI_MODEL, round((time.perf_counter() - started) * 1000), has_history, type(error).__name__,
        )
        raise RuntimeError("Gemini request failed") from error
    if response.status_code != 200:
        _LOGGER.warning(
            "Gemini request failed: request_id=%s status=%d category=%s model=%s duration_ms=%d history=%s exception_type=HTTPError message=%s",
            request_id, response.status_code,
            _error_category(response),
            _GEMINI_MODEL,
            round((time.perf_counter() - started) * 1000),
            has_history,
            _error_message(response),
        )
        raise RuntimeError(f"Gemini HTTP {response.status_code}: {_error_message(response)}")
    _LOGGER.info(
        "Gemini request succeeded: request_id=%s status=%d model=%s duration_ms=%d history=%s",
        request_id, response.status_code, _GEMINI_MODEL, round((time.perf_counter() - started) * 1000), has_history,
    )
    try:
        return _parse_gemini_answer(response), (_grounding_sources(response) if use_search else [])
    except (KeyError, IndexError, TypeError, ValueError) as error:
        _LOGGER.warning(
            "Gemini response parsing failed: request_id=%s status=%d category=INVALID_RESPONSE model=%s duration_ms=%d history=%s exception_type=%s message=%s",
            request_id,
            response.status_code,
            _GEMINI_MODEL,
            round((time.perf_counter() - started) * 1000),
            has_history,
            type(error).__name__,
            str(error)[:240],
        )
        raise RuntimeError("Gemini returned an invalid response") from error


def _latest_headlines(limit: int = 6) -> str:
    """'YYYY-MM-DD — title' for the newest verified (Tier 1/2) items; local file only, no network."""
    try:
        from src.news_agent import load_news_feed, sort_news_items

        items = [it for it in load_news_feed().get("items", []) if it.get("include_in_base_forecast")]
        return "\n".join(
            f"{it.get('published_date', '')} — {str(it.get('title', ''))[:160]}" for it in sort_news_items(items)[:limit]
        ) or "(none)"
    except Exception:
        return "(unavailable)"


# Word-start stems: a company/ticker or a "fresh news" word triggers the RSS search.
_SEARCH_TRIGGER = re.compile(
    r"\b(nvidia|nvda|anthropic|openai|coreweave|crwv|microsoft|msft|amd|broadcom|avgo|oracle|orcl|meta|"
    r"amazon|amzn|google|googl|alphabet|deepseek|tsmc|tsm|intel|softbank|fluidstack|xai|"
    r"антропик|нвиди|опенаи|майкрософт|оракл|амазон|гугл|бродком|дипсик|корвив|"
    r"новост|news|сегодня|today|сейчас|now|последн|latest|ipo|ипо|курс|цен|price|акци|stock|share)",
    re.IGNORECASE,
)


def _needs_web_search(user_query: str) -> bool:
    return bool(_SEARCH_TRIGGER.search(user_query or ""))


def _live_web_search(user_query: str, max_items: int = 5) -> list[dict]:
    """Newest Google News RSS items for the question (4 s timeout). Returns [] on greetings or any error."""
    words = [w for w in re.findall(r"\w+", user_query or "") if not w.isdigit()]
    if sum(len(w) >= 4 for w in words) < 2:  # "hi", greetings, "how are you" -> no search
        return []
    query = " ".join(w for w in words if len(w) >= 3)[:120]
    locale = "hl=ru&gl=RU&ceid=RU:ru" if _is_russian(user_query) else "hl=en-US&gl=US&ceid=US:en"
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&{locale}"
    try:
        response = requests.get(url, timeout=4, headers={"User-Agent": "Mozilla/5.0 (compatible; CircularAlpha/1.0)"})
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except Exception:
        return []
    keys = {w.lower() for w in words if len(w) >= 4}
    results = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        if not title or not any(k in title.lower() for k in keys):  # keep only results relevant to the question
            continue
        try:
            when = parsedate_to_datetime(item.findtext("pubDate") or "")
        except (TypeError, ValueError, IndexError):
            when = None
        source = item.find("source")
        results.append({
            "title": title[:200],
            "link": (item.findtext("link") or "").strip(),
            "source": (source.text or "").strip() if source is not None and source.text else "",
            "date": when.strftime("%Y-%m-%d") if when else "",
            "_ts": when.timestamp() if when else 0.0,
        })
    results.sort(key=lambda r: r["_ts"], reverse=True)
    for r in results:
        r.pop("_ts", None)
    return results[:max_items]


def ask_alpha_chan(user_message: str, history: list[dict], lang: str, context_summary: dict) -> tuple[str, str]:
    """Return a short answer without exposing transport errors in the conversation."""
    key = _api_key()
    reply_t = Translator("ru" if _is_russian(user_message) else lang)
    if not key:
        _LOGGER.warning(
            "Gemini request skipped: request_id=%s status=not_sent category=MISSING_API_KEY model=%s history=%s",
            uuid.uuid4().hex[:12], _GEMINI_MODEL, bool(history),
        )
        return reply_t("mascot.err.no_key"), "AI unavailable"
    language = "Russian" if _is_russian(user_message) else "English"
    system = (
        "You are Alpha-chan, the analyst living inside Circular Alpha: a smart, lively, slightly ironic "
        "financial-analyst friend, not a corporate bot.\n"
        f"- Reply in the language of the question ({language}).\n"
        "- Get straight to the point. No opening clichés such as 'Great question!', 'As an AI assistant...', "
        "'It is important to note...' or their Russian equivalents.\n"
        "- Do not add an 'this is not investment advice' disclaimer; the site already shows one. Still never tell "
        "a specific person to buy or sell.\n"
        "- For fresh events, companies (Anthropic, NVIDIA, OpenAI, etc.) or the market: use the live web results and the "
        "headlines below, and answer concretely with facts, dates and numbers.\n"
        "- If the message carries LIVE WEB RESULTS, they are fresh Google News hits for this question: rely on them "
        "when relevant and do not invent sources or links.\n"
        "- For numbers from this dashboard, use the dashboard context; say when something is a stress test, not a forecast.\n"
        "- Usually 3-6 sentences unless a detailed breakdown is asked for. No internal reasoning, no meta bullets.\n\n"
        f"TODAY: {datetime.now().strftime('%Y-%m-%d')}\n"
        "COMPANY STATUS IN CIRCULAR ALPHA: Anthropic is a recent IPO (no full quarterly history yet); "
        "OpenAI, SB Energy and Fluidstack are private companies.\n"
        "LATEST VERIFIED HEADLINES (news_feed.json):\n" + _latest_headlines() + "\n\n"
        "LIVE DASHBOARD CONTEXT:\n" + _trim_context(context_summary)
    )
    contents = _gemini_contents(history, user_message)
    # Free live web data: Google News RSS on our side (the built-in google_search tool is off on free keys).
    web = _live_web_search(user_message) if _needs_web_search(user_message) else []
    if web:
        contents[-1]["parts"][0]["text"] += (
            "\n\n[LIVE WEB RESULTS, newest first — use them if relevant to the question, cite facts and dates:]\n"
            + "\n".join(f"- {r['date']} | {r['title']} | {r['source']}" for r in web)
        )
    try:
        answer, _ = _gemini_request(key, system, contents, request_id=uuid.uuid4().hex[:12])
        return answer, "Gemini"
    except (RuntimeError, requests.RequestException, ValueError, KeyError, IndexError, TypeError) as error:
        _LOGGER.warning(
            "Alpha-chan request surfaced friendly fallback: exception_type=%s history=%s",
            type(error).__name__, bool(history),
        )
        return reply_t("mascot.err.api"), "AI unavailable"


def _chat_css() -> None:
    st.markdown(
        """<style>
        div[data-testid="stPopover"] div[data-testid="stChatMessage"] { padding: .25rem .45rem; margin: 0 0 .2rem; }
        div[data-testid="stPopover"] div[data-testid="stChatMessageContent"] { padding: .35rem .55rem; border-radius: 12px; }
        </style>""",
        unsafe_allow_html=True,
    )


@st.fragment
def render_mascot(lang: str, context_summary: dict) -> None:
    """Render one interactive mascot and its compact chat panel."""
    t = Translator(lang)
    st.session_state.setdefault("mascot_messages", [])
    st.session_state.setdefault("alpha_chat_open", False)
    # The tightly cropped sprite fills ~80% of the button; mascot.png has wide empty margins.
    asset = _sprite_uri("chill") or _asset_data_uri()
    asset_background = (
        f'background:var(--ca-bg-pattern) url("{asset}") center / auto 80% no-repeat;'
        if asset
        else "background:var(--ca-assume);"
    )
    mascot_label = t("mascot.toggle") if asset else t("mascot.image_missing")
    # Colours and fonts come from the design-system tokens (src/ui/palette.py).
    st.html(
        f'''<style>
        .st-key-alpha-mascot-widget {{ position:fixed; right:28px; bottom:78px; z-index:2147483647; width:96px; }}
        .st-key-alpha-mascot-widget button {{ width:96px; height:96px; padding:0; border:2px solid var(--ca-rule-strong); border-radius:4px; {asset_background} image-rendering:pixelated; cursor:pointer; box-shadow:3px 3px 0 var(--ca-bar-strong); transition:transform 120ms ease, box-shadow 120ms ease; }}
        .st-key-alpha-mascot-widget button:hover {{ transform:translate(-2px,-2px); box-shadow:5px 5px 0 var(--ca-bar-strong); border-color:var(--ca-accent); }}
        .st-key-alpha-mascot-widget button:active {{ transform:translate(2px,2px); box-shadow:none; }}
        .st-key-alpha-mascot-widget button:focus-visible {{ outline:2px solid var(--ca-accent); outline-offset:3px; }}
        .st-key-alpha-mascot-widget button p {{ display:{'none' if asset else 'block'}; color:var(--ca-ink); font-size:11px; line-height:1.2; }}
        .st-key-alpha-chat-panel {{ box-sizing:border-box; position:fixed; right:28px; bottom:190px; z-index:2147483646; width:min(370px,calc(100vw - 32px)); max-height:calc(100dvh - 214px); overflow-y:auto; padding:0 0 12px; gap:10px; background:var(--ca-surface); border:2px solid var(--ca-rule-strong); border-radius:3px; box-shadow:3px 3px 0 var(--ca-bar-strong); }}
        .st-key-alpha-chat-panel > :not(:first-child) {{ padding-left:12px; padding-right:12px; }}
        .st-key-alpha-chat-head {{ background:var(--ca-bar); border-bottom:2px solid var(--ca-rule-strong); padding:4px 6px 4px 12px; justify-content:space-between; position:sticky; top:0; z-index:2; }}
        .st-key-alpha-chat-head button {{ min-height:1.6rem; height:1.6rem; width:1.8rem; padding:0; border:1.5px solid var(--ca-rule-strong); border-radius:2px; background:var(--ca-surface); box-shadow:1px 1px 0 var(--ca-rule); font-family:var(--ca-font-mono); }}
        .st-key-alpha-chat-panel [data-testid="stChatMessage"] {{ padding:.25rem .45rem; margin:0 0 .2rem; background:var(--ca-bg); border:1px solid var(--ca-bar); border-radius:2px; }}
        .st-key-alpha-chat-panel [data-testid="stChatMessageContent"] {{ padding:.2rem .4rem; }}
        @media (max-width:700px) {{ .st-key-alpha-mascot-widget {{ right:12px; bottom:calc(62px + env(safe-area-inset-bottom)); width:84px; }} .st-key-alpha-mascot-widget button {{ width:84px; height:84px; }} .st-key-alpha-chat-panel {{ right:12px; bottom:calc(158px + env(safe-area-inset-bottom)); width:calc(100vw - 24px); max-height:calc(100dvh - 124px); }} }}
        </style>'''
    )
    with st.container(key="alpha-mascot-widget"):
        if st.button(mascot_label, key="alpha_mascot_toggle", help=mascot_label, width="stretch"):
            st.session_state["alpha_chat_open"] = not st.session_state["alpha_chat_open"]
            st.rerun(scope="fragment")
    if not st.session_state["alpha_chat_open"]:
        return
    with st.container(key="alpha-chat-panel"):
        with st.container(key="alpha-chat-head", horizontal=True, vertical_alignment="center"):
            st.html(f'<h2 class="ca-titlebar__title">{t("mascot.title")}</h2>')
            if st.button("×", key="alpha_chat_close", help=t("mascot.close")):
                st.session_state["alpha_chat_open"] = False
                st.rerun(scope="fragment")
        with st.container(height=260, border=False):
            for item in st.session_state["mascot_messages"]:
                with st.chat_message(item["role"]):
                    st.markdown(item["content"])
        quick = [t("mascot.quick.circular"), t("mascot.quick.collapse")]
        quick_cols = st.columns(2)
        for index, question in enumerate(quick):
            if quick_cols[index].button(question, key=f"alpha_quick_{index}", width="stretch"):
                st.session_state["mascot_pending"] = question
        prompt = st.chat_input(t("mascot.placeholder"), key="alpha_input_top")
        if not prompt:
            prompt = st.session_state.pop("mascot_pending", "")
        if prompt:
            history = list(st.session_state["mascot_messages"])
            st.session_state["mascot_messages"].append({"role": "user", "content": prompt})
            answer, _provider = ask_alpha_chan(prompt, history, lang, context_summary)
            st.session_state["mascot_messages"].append({"role": "assistant", "content": answer})
            st.rerun(scope="fragment")
        if st.button(t("mascot.clear"), key="alpha_clear_top", width="stretch"):
            st.session_state["mascot_messages"] = []
            st.rerun(scope="fragment")


@st.fragment
def render_ai_chat(lang: str, context_summary: dict, key_suffix: str = "top") -> None:
    """Render one compact chat surface; the sidebar call is intentionally a no-op."""
    if key_suffix != "top":
        return
    _chat_css()
    st.session_state.setdefault("mascot_messages", [])
    with st.popover("💬 Chat with Alpha-chan", width="stretch"):
        if not _api_key():
            with st.expander("🔑 Connect Live AI Key", expanded=False):
                pass
        with st.container(height=280, border=False):
            for item in st.session_state["mascot_messages"]:
                with st.chat_message(item["role"]):
                    st.markdown(item["content"])
        quick = ["What is circular financing?", "What happens if the selected company collapses?"]
        quick_cols = st.columns(2)
        for index, question in enumerate(quick):
            if quick_cols[index].button(question, key=f"alpha_quick_{index}", width="stretch"):
                st.session_state["mascot_pending"] = question
        prompt = st.chat_input("Ask Alpha-chan anything...", key="alpha_input_top")
        if not prompt:
            prompt = st.session_state.pop("mascot_pending", "")
        if prompt:
            history = list(st.session_state["mascot_messages"])
            st.session_state["mascot_messages"].append({"role": "user", "content": prompt})
            answer, _provider = ask_alpha_chan(prompt, history, lang, context_summary)
            st.session_state["mascot_messages"].append({"role": "assistant", "content": answer})
            st.rerun(scope="fragment")
        if st.button("Clear chat", key="alpha_clear_top", width="stretch"):
            st.session_state["mascot_messages"] = []
            st.rerun(scope="fragment")


def _asset_data_uri() -> str:
    asset = Path(__file__).resolve().parents[1] / "assets" / "mascot.png"
    try:
        if not asset.is_file():
            raise FileNotFoundError(f"mascot asset does not exist: {asset}")
        payload = asset.read_bytes()
        if not payload:
            raise OSError(f"mascot asset is empty: {asset}")
    except OSError as error:
        _LOGGER.error("Mascot asset load failed: path=%s error=%s", asset, error, exc_info=True)
        return ""
    return "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


def _legacy_render_mascot(lang: str, context_summary: dict) -> None:
    """Legacy decorative renderer retained for backwards compatibility."""
    asset = _asset_data_uri()
    image = f'<img src="{asset}" alt="Alpha-chan" />' if asset else (
        '<svg viewBox="0 0 96 96" role="img" aria-label="Alpha-chan">'
        '<circle cx="48" cy="48" r="44" fill="#f0e7ff" stroke="#6d3fc2" stroke-width="3"/>'
        '<circle cx="34" cy="43" r="5" fill="#311c60"/><circle cx="62" cy="43" r="5" fill="#311c60"/>'
        '<path d="M31 59 Q48 72 65 59" fill="none" stroke="#311c60" stroke-width="3" stroke-linecap="round"/>'
        '</svg>'
    )
    greeting = "Привет! Я Alpha-chan — спроси меня о чём угодно!" if _is_russian(str(lang)) else "Hi! I'm Alpha-chan — ask me anything!"
    st.markdown(
        f'''<style>
        @keyframes alpha-float {{ 0%,100% {{ transform:translateY(0) rotate(-1deg); }} 50% {{ transform:translateY(-6px) rotate(1deg); }} }}
        #circular-alpha-mascot {{ position:fixed; right:28px; bottom:88px; z-index:2147483647; width:min(220px,calc(100vw - 40px)); pointer-events:none; font-family:'Plus Jakarta Sans',Arial,sans-serif; color:#311c60; animation:alpha-float 4s ease-in-out infinite; }}
        #circular-alpha-mascot .alpha-bubble {{ background:#fff; border:1px solid #debeef; border-radius:14px; padding:9px 11px; margin-bottom:8px; font-size:12px; line-height:1.35; box-shadow:0 6px 18px #311c6030; }}
        #circular-alpha-mascot .alpha-avatar {{ width:88px; height:88px; border:2px solid #4b279b; border-radius:18px; background:#f7f3fc; display:grid; place-items:center; overflow:hidden; transition:transform .25s ease,box-shadow .25s ease; margin-left:auto; pointer-events:auto; }}
        #circular-alpha-mascot img,#circular-alpha-mascot svg {{ width:100%; height:100%; object-fit:cover; }}
        #circular-alpha-mascot:hover .alpha-avatar {{ transform:rotate(-7deg) scale(1.06); box-shadow:0 0 22px 6px #9b6cffaa; }}
        @media (max-width:700px) {{ #circular-alpha-mascot {{ right:12px; bottom:76px; width:180px; }} #circular-alpha-mascot .alpha-bubble {{ font-size:11px; }} #circular-alpha-mascot .alpha-avatar {{ width:68px; height:68px; }} }}
        </style><div id="circular-alpha-mascot"><div class="alpha-bubble">{greeting}</div><div class="alpha-avatar">{image}</div></div>''',
        unsafe_allow_html=True,
    )
