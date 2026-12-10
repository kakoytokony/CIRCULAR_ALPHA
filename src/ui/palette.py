"""Single source of truth for the Circular Alpha colour and type tokens.

Both the CSS design system (emitted as ``:root`` custom properties by
``src.ui.layout.inject_theme``) and every chart theme (Plotly + Matplotlib in
``src.ui.charts``) read from these dictionaries, so the UI and the charts can
never drift apart.
"""
from __future__ import annotations

# --- Colour tokens (Y2K retro desktop, lavender family) ----------------------
COLORS: dict[str, str] = {
    # Surfaces
    "bg": "#F8F3FB",            # page background
    "bg-pattern": "#F0E6F7",    # faint grid drawn over the page background
    "surface": "#FDFAFF",       # inside windows, under text, tables and charts
    "bar": "#E1D4EF",           # window title bars, inactive folder tabs, gridlines
    "bar-strong": "#C6B4E3",    # hard retro shadow, secondary panels
    # Rules
    "rule": "#A28FCB",          # thin dividers, hairline frames
    "rule-strong": "#7C6BB1",   # window borders
    # Text
    "ink": "#330C4B",           # body text (deep purple instead of black)
    "muted": "#5B4B8A",         # captions, metadata, axis titles
    # Accents
    "accent": "#51017C",        # Purple Iris: active tab, primary actions, lead series
    "accent-2": "#711E7B",      # Eminence: links, secondary emphasis
    # Semantic
    "risk": "#B9379D",          # Sunset Lavender: high risk, bubble, critical
    "risk-strong": "#9C1652",   # berry-red: the red of the risk traffic light
    "warn": "#E3A88A",          # Fawn: amber / warning
    "assume": "#EEDAA5",        # Maize: assumptions
    "on-accent": "#FDFAFF",     # text on accent fills
}

# --- Type tokens (all four families ship Cyrillic) ----------------------------
FONTS: dict[str, str] = {
    "display": '"Pixelify Sans", "IBM Plex Mono", ui-monospace, monospace',
    "head": '"IBM Plex Serif", "PT Serif", ui-serif, serif',
    "body": '"IBM Plex Sans", "PT Sans", ui-sans-serif, sans-serif',
    "mono": '"IBM Plex Mono", "JetBrains Mono", ui-monospace, monospace',
}

GOOGLE_FONTS_URL = (
    "https://fonts.googleapis.com/css2?"
    "family=IBM+Plex+Mono:wght@400;500;600"
    "&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400"
    "&family=IBM+Plex+Serif:wght@500;600"
    "&family=Pixelify+Sans:wght@500;600"
    "&display=swap"
)

# --- Chart roles derived from the tokens --------------------------------------
C = COLORS

# Ordered categorical sequence: lead series first, never cycled past four.
SERIES: list[str] = [C["accent"], C["risk"], C["rule-strong"], C["warn"]]

# Contagion network: relationship type -> edge colour.
EDGE_COLORS: dict[str, str] = {
    "investment": C["accent"],
    "supplier_customer": C["rule-strong"],
    "commercial_agreement": C["rule"],
    "guarantee": C["risk"],
    "financing": C["warn"],
}
EDGE_FALLBACK = C["muted"]

# Contagion network: distance from the stressed company -> node colour.
NODE_COLORS: dict[str, str] = {
    "selected": C["risk-strong"],
    "hop1": C["risk"],
    "hop2": C["warn"],
    "other": C["bar"],
}

# Sequential scale (correlation 0 -> 1) and diverging scale (sentiment -1 -> +1).
SEQUENTIAL_SCALE: list[list] = [
    [0.0, C["surface"]],
    [0.35, C["bar"]],
    [0.6, C["rule"]],
    [0.85, C["accent-2"]],
    [1.0, C["accent"]],
]
DIVERGING_SCALE: list[list] = [
    [0.0, C["risk-strong"]],
    [0.3, C["risk"]],
    [0.5, C["bar"]],
    [0.7, C["rule-strong"]],
    [1.0, C["accent"]],
]


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Translucent variant of a palette colour (for fills under a line)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def css_root_block() -> str:
    """The ``:root`` token block injected ahead of ``theme.css``."""
    lines = [f"  --ca-{name}: {value};" for name, value in COLORS.items()]
    lines += [f"  --ca-font-{name}: {value};" for name, value in FONTS.items()]
    return ":root {\n" + "\n".join(lines) + "\n}\n"
