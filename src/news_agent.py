"""Daily 10:00 AM Almaty (UTC+5) AI News Intelligence & Credibility Agent.

Responsibilities:
1. Fetch daily AI infrastructure, circular financing, data-center credit, and tracked-company news
   via RSS feeds (or optional NewsAPI) when run on schedule (.github/workflows/daily_news_agent.yml
   at 05:00 UTC = 10:00 Asia/Almaty) or manually via `python -m src.news_agent`.
2. Classify every source into a strict 3-tier credibility rubric:
   - Tier 1 (Verified Institutional / Primary): SEC, company IR, Reuters, Bloomberg, WSJ, FT, J.P. Morgan
   - Tier 2 (Trade / Tech Press — Verify): The Information, CNBC, Data Center Dynamics, TechCrunch
   - Tier 3 (Unverified / Rumor / Tabloid — Flagged): anonymous blogs, social rumors, unverified outlets
3. Filter for topic relevance, score financial sentiment (-1.0 to +1.0), and produce an analytical
   summary of how each credible item shifts company contagion risk (separate from pure quant numbers).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

ALMATY_TZ = timezone(timedelta(hours=5))
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FEED_PATH = BASE_DIR / "data" / "news_feed.json"

TIER1_DOMAINS = {
    "sec.gov", "reuters.com", "bloomberg.com", "wsj.com", "ft.com",
    "jpmorganmarkets.com", "jpmorgan.com", "openai.com", "anthropic.com",
    "nvidianews.nvidia.com", "investor.nvidia.com", "investors.broadcom.com",
    "newsroom.amd.com", "microsoft.com", "aboutamazon.com", "abc.xyz",
    "investor.atmeta.com", "investors.coreweave.com", "investor.oracle.com",
}

TIER2_DOMAINS = {
    "cnbc.com", "theinformation.com", "datacenterdynamics.com",
    "techcrunch.com", "semianalysis.com", "barrons.com", "marketwatch.com",
    "geekwire.com", "scmp.com",
}

RUMOR_KEYWORDS = {
    "rumor", "rumour", "unconfirmed", "anonymous post", "leaked tweet",
    "reddit", "speculation", "gossip", "insider claims without evidence",
    "tabloid", "benzinga", "seekingalpha", "zerohedge",
}

TOPIC_KEYWORDS = {
    "circular financing", "vendor financing", "data center", "gpu", "ai capex",
    "credit spread", "high yield", "moratorium", "backstop", "guarantee",
    "spv", "neocloud", "ipo", "s-1", "debt", "bond", "lease", "compute",
    "chip", "datacenter", "power", "antitrust", "default", "downgrade",
}

ENTITY_ALIASES = {
    "C001": ["nvidia", "nvda"],
    "C002": ["microsoft", "msft", "azure"],
    "C003": ["oracle", "orcl", "oci"],
    "C004": ["amd", "advanced micro devices"],
    "C005": ["coreweave", "crwv"],
    "C006": ["openai", "chatgpt"],
    "C007": ["amazon", "amzn", "aws"],
    "C008": ["alphabet", "google", "googl"],
    "C009": ["meta", "facebook"],
    "C010": ["anthropic", "claude"],
    "C011": ["broadcom", "avgo", "hock tan"],
    "C012": ["sb energy", "softbank"],
    "C013": ["fluidstack"],
    "C014": ["applied digital", "apld"],
    "C015": ["galaxy digital", "glxy", "helios"],
    "C016": ["blackstone", "bx"],
}

NEGATIVE_LEXICON = {
    "moratorium": -0.6, "default": -0.9, "distressed": -0.8, "widened": -0.45,
    "selloff": -0.5, "tumbled": -0.55, "plunge": -0.65, "crash": -0.8,
    "bubble": -0.5, "fear": -0.4, "delay": -0.45, "delays": -0.45,
    "ban": -0.7, "backlash": -0.5, "crowding out": -0.35, "downgrade": -0.75,
    "risk": -0.25, "nervous": -0.35, "wary": -0.35, "reluctant": -0.4,
    "loss": -0.45, "losing": -0.4, "investigation": -0.55, "subpoena": -0.6,
    "cutback": -0.6, "pause": -0.45, "pullback": -0.4,
}

POSITIVE_LEXICON = {
    "approved": 0.45, "rallied": 0.45, "strong demand": 0.5, "validated": 0.35,
    "insulated": 0.35, "relief": 0.3, "stabilize": 0.35, "outperforming": 0.4,
    "surpassed": 0.4, "tighter": 0.35, "growth": 0.25, "upgrade": 0.6,
}


def classify_source_credibility(url: str, source_name: str, text: str) -> tuple[str, str, bool]:
    """Return (tier_label, badge, include_in_base_model)."""
    host = urllib.parse.urlparse(url or "").netloc.lower().replace("www.", "")
    combined = f"{source_name} {text}".lower()

    if any(k in combined for k in RUMOR_KEYWORDS):
        return "Tier 3 — Unverified / Rumor", "⚠️ RUMOR / UNVERIFIED", False
    if any(host.endswith(d) for d in TIER1_DOMAINS) or any(
        s in source_name.lower() for s in ("j.p. morgan", "wall street journal", "wsj", "bloomberg", "reuters", "financial times", "sec")
    ):
        return "Tier 1 — Verified Primary / Institutional", "✅ VERIFIED", True
    if any(host.endswith(d) for d in TIER2_DOMAINS):
        return "Tier 2 — Trade / Financial Press", "ℹ️ TRADE PRESS", True
    return "Tier 3 — Unverified / Rumor", "⚠️ UNVERIFIED SOURCE", False


def score_financial_sentiment(text: str) -> float:
    """Deterministic financial sentiment scorer in [-1.0, +1.0] (transparent, zero-key)."""
    low = text.lower()
    score = 0.0
    hits = 0
    for term, weight in NEGATIVE_LEXICON.items():
        if term in low:
            score += weight
            hits += 1
    for term, weight in POSITIVE_LEXICON.items():
        if term in low:
            score += weight
            hits += 1
    if hits == 0:
        return 0.0
    return round(max(-1.0, min(1.0, score / max(1.0, hits ** 0.6))), 2)


def detect_entities(text: str) -> list[str]:
    low = text.lower()
    found = []
    for cid, aliases in ENTITY_ALIASES.items():
        if any(re.search(rf"\b{re.escape(a)}\b", low) for a in aliases):
            found.append(cid)
    return found


def is_topic_relevant(text: str) -> bool:
    low = text.lower()
    has_topic = any(k in low for k in TOPIC_KEYWORDS)
    has_entity = len(detect_entities(low)) > 0
    return has_topic and has_entity


FEED_TIMEOUT_S = 4
STALE_AFTER_HOURS = 6


def _iso_date(raw: str) -> str:
    """Normalize an RSS pubDate ('Wed, 26 Nov 2026 ...') or ISO string to 'YYYY-MM-DD'; '' if unknown."""
    raw = (raw or "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw):
        return raw[:10]
    try:
        return parsedate_to_datetime(raw).strftime("%Y-%m-%d")
    except (TypeError, ValueError, IndexError):
        pass
    try:
        return datetime.strptime(raw[:16], "%a, %d %b %Y").strftime("%Y-%m-%d")
    except ValueError:
        return ""


def _fetch_one(query: str) -> ET.Element | None:
    # `when:7d` makes Google return recent items; without it results are relevance-ranked
    # and the same weeks-old headlines come back every run.
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query + ' when:7d')}&hl=en-US&gl=US&ceid=US:en"
    try:
        resp = requests.get(url, timeout=FEED_TIMEOUT_S, headers={"User-Agent": "CircularAlphaNewsAgent/2.0"})
        resp.raise_for_status()
        return ET.fromstring(resp.content)
    except Exception:
        return None


def fetch_daily_rss_news(queries: list[str] | None = None, max_per_query: int = 30) -> tuple[list[dict], int]:
    """Fetch fresh headlines from Google News RSS in parallel. Returns (items, feeds_reached)."""
    if queries is None:
        queries = [
            "AI circular financing NVIDIA OpenAI Anthropic Broadcom",
            "data center credit spread CoreWeave hyperscaler debt",
            "data center moratorium Texas Ohio Georgia AI capex",
            "NVIDIA OpenAI Microsoft Oracle AI data center deal",
        ]
    items = []
    seen_titles = set()
    now_almaty = datetime.now(ALMATY_TZ).isoformat()

    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        roots = list(pool.map(_fetch_one, queries))
    feeds_ok = sum(r is not None for r in roots)

    for root in roots:
        if root is None:
            continue
        for entry in root.findall(".//item")[:max_per_query]:
            title = (entry.findtext("title") or "").strip()
            link = (entry.findtext("link") or "").strip()
            pub_date = (entry.findtext("pubDate") or "").strip()
            source_el = entry.find("source")
            source_name = (source_el.text or "Unknown").strip() if source_el is not None else "Unknown"
            source_url = source_el.attrib.get("url", link) if source_el is not None else link

            if not title or title in seen_titles:
                continue
            seen_titles.add(title)

            if not is_topic_relevant(title):
                continue

            tier, badge, include_base = classify_source_credibility(source_url, source_name, title)
            sentiment = score_financial_sentiment(title)
            entities = detect_entities(title)
            items.append({
                "published_date": _iso_date(pub_date) or now_almaty[:10],
                "fetched_at_almaty": now_almaty,
                "title": title,
                "source_name": source_name,
                "source_url": link,
                "credibility_tier": tier,
                "credibility_badge": badge,
                "include_in_base_forecast": include_base,
                "sentiment_score": sentiment,
                "affected_company_ids": entities,
                "analytical_takeaway": (
                    f"Auto-classified ({tier}). Sentiment {sentiment:+.2f}. "
                    + ("Excluded from base shock model due to unverified/rumor source." if not include_base else "Included in news-adjusted contagion stress layer.")
                ),
            })
    return items, feeds_ok


def load_news_feed(path: Path = DEFAULT_FEED_PATH) -> dict:
    if not path.exists():
        return {"last_run_almaty": "Never", "schedule": "Daily 10:00 Asia/Almaty (05:00 UTC)", "items": []}
    return json.loads(path.read_text(encoding="utf-8"))


def get_company_sentiment_map(feed: dict, include_unverified: bool = False) -> dict[str, float]:
    """Aggregate average news sentiment per company_id from the daily feed."""
    buckets: dict[str, list[float]] = {}
    for item in feed.get("items", []):
        if not include_unverified and not item.get("include_in_base_forecast", False):
            continue
        score = float(item.get("sentiment_score", 0.0))
        for cid in item.get("affected_company_ids", []):
            buckets.setdefault(str(cid), []).append(score)
    return {cid: round(sum(vals) / len(vals), 3) for cid, vals in buckets.items() if vals}


def _tier_rank(item: dict) -> int:
    tier = str(item.get("credibility_tier", ""))
    return 0 if tier.startswith("Tier 1") else 1 if tier.startswith("Tier 2") else 2


def sort_news_items(items: list[dict]) -> list[dict]:
    """Newest first (RFC-2822 or ISO dates); same/unknown date -> Tier 1, Tier 2, then Tier 3."""
    def key(it: dict):
        iso = _iso_date(str(it.get("published_date") or it.get("published") or it.get("date") or ""))
        try:
            ordinal = datetime.strptime(iso, "%Y-%m-%d").toordinal()
        except ValueError:
            ordinal = 0  # unparseable dates sink to the bottom
        return (-ordinal, _tier_rank(it))
    return sorted(items, key=key)


def feed_age_hours_from_run(feed: dict, path: Path = DEFAULT_FEED_PATH) -> float:
    """Age by ``last_run_almaty`` ('YYYY-MM-DD HH:MM +05 ...'); falls back to the file mtime."""
    try:
        run = datetime.strptime(str(feed.get("last_run_almaty", ""))[:16], "%Y-%m-%d %H:%M").replace(tzinfo=ALMATY_TZ)
        return (datetime.now(ALMATY_TZ) - run).total_seconds() / 3600.0
    except ValueError:
        return feed_age_hours(path)


def refresh_if_stale(max_age_hours: float = STALE_AFTER_HOURS, budget_s: float = 8.0, path: Path = DEFAULT_FEED_PATH) -> dict:
    """Return the local feed; if older than ``max_age_hours``, refresh it once first.

    The refresh runs in a daemon thread joined with a hard ``budget_s`` timeout, so a slow or dead network
    can never hang the page: on timeout or error the local file is returned unchanged.
    """
    feed = load_news_feed(path)
    if feed_age_hours_from_run(feed, path) < max_age_hours:
        return feed
    box: dict = {}

    def _work():
        try:
            box["result"] = run_daily_update(path)
        except Exception:
            pass

    worker = threading.Thread(target=_work, name="news-refresh", daemon=True)
    worker.start()
    worker.join(budget_s)
    result = box.get("result")
    if result and result.get("feeds_ok", 0) > 0:
        return {k: v for k, v in result.items() if k not in ("feeds_ok", "new_items")}
    return feed


def feed_age_hours(path: Path = DEFAULT_FEED_PATH) -> float:
    """Hours since the local feed file was written (inf if missing). Pure stat call, no I/O on content."""
    try:
        return (time.time() - path.stat().st_mtime) / 3600.0
    except OSError:
        return float("inf")


def run_daily_update(path: Path = DEFAULT_FEED_PATH) -> dict:
    """Fetch RSS in parallel and merge new items into data/news_feed.json, newest first.

    Returns the payload plus ``feeds_ok`` (feeds reached). When no feed answers, the file is
    left untouched and the existing feed is returned with ``feeds_ok == 0``.
    """
    existing = load_news_feed(path)
    fetched, feeds_ok = fetch_daily_rss_news()
    if feeds_ok == 0:
        return {**existing, "feeds_ok": 0, "new_items": 0}
    old_items = existing.get("items", [])
    for it in old_items:  # migrate legacy 'Wed, 26 Nov 2026' dates so sorting works
        it["published_date"] = _iso_date(str(it.get("published_date", ""))) or str(it.get("published_date", ""))
    existing_titles = {it["title"] for it in old_items}
    new_items = [it for it in fetched if it["title"] not in existing_titles]
    merged = sort_news_items(new_items + old_items)
    payload = {
        "last_run_almaty": datetime.now(ALMATY_TZ).strftime("%Y-%m-%d %H:%M +05 (Asia/Almaty)"),
        "schedule": "Daily 10:00 Asia/Almaty (05:00 UTC) via GitHub Actions",
        "items": merged[:60],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)  # atomic: readers never see a half-written file
    return {**payload, "feeds_ok": feeds_ok, "new_items": len(new_items)}


if __name__ == "__main__":
    result = run_daily_update()
    print(f"News Agent: feeds_ok={result['feeds_ok']} new={result['new_items']} total={len(result['items'])} at {result.get('last_run_almaty')}")
    if result["feeds_ok"] == 0:
        raise SystemExit("No RSS feed reachable")
