"""Chart themes (Plotly for the app, Matplotlib for the evidence PNGs).

Both are built from ``src.ui.palette`` so charts share the page's tokens:
surface ``#FDFAFF``, grid ``#E1D4EF``, axis text ``#330C4B`` and the ordered
series ``#51017C, #B9379D, #7C6BB1, #E3A88A``. Only presentation lives here;
no data is transformed.
"""
from __future__ import annotations

from src.ui.palette import COLORS as C
from src.ui.palette import SEQUENTIAL_SCALE, SERIES

TEMPLATE_NAME = "circular_y2k"
PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

_BODY = "IBM Plex Sans, PT Sans, sans-serif"
_HEAD = "IBM Plex Serif, PT Serif, serif"
_MONO = "IBM Plex Mono, JetBrains Mono, monospace"


def register_plotly_theme() -> None:
    """Register the template and make it the default for px and go figures."""
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio

    if TEMPLATE_NAME in pio.templates and pio.templates.default == TEMPLATE_NAME:
        return

    axis = dict(
        gridcolor=C["bar"],
        gridwidth=1,
        griddash="solid",
        linecolor=C["rule"],
        linewidth=1.5,
        zerolinecolor=C["rule"],
        zerolinewidth=1,
        tickcolor=C["rule"],
        tickfont=dict(family=_MONO, size=11, color=C["ink"]),
        title=dict(font=dict(family=_BODY, size=12, color=C["muted"]), standoff=10),
        showline=True,
        automargin=True,
    )
    template = go.layout.Template(
        layout=dict(
            font=dict(family=_BODY, size=12, color=C["ink"]),
            title=dict(
                font=dict(family=_HEAD, size=15, color=C["ink"]),
                x=0.0, xanchor="left", xref="paper",
                y=1.0, yanchor="top", yref="container", pad=dict(t=14),
            ),
            paper_bgcolor=C["surface"],
            plot_bgcolor=C["surface"],
            colorway=SERIES,
            xaxis=axis,
            yaxis=axis,
            legend=dict(
                bgcolor="rgba(0,0,0,0)",
                bordercolor=C["bar"],
                font=dict(family=_BODY, size=11, color=C["ink"]),
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0.0,
                title=dict(text=""),
            ),
            hoverlabel=dict(
                bgcolor=C["surface"],
                bordercolor=C["accent"],
                font=dict(family=_MONO, size=12, color=C["ink"]),
            ),
            coloraxis=dict(
                colorscale=SEQUENTIAL_SCALE,
                colorbar=dict(
                    outlinecolor=C["rule"],
                    outlinewidth=1,
                    tickfont=dict(family=_MONO, size=11, color=C["ink"]),
                    title=dict(font=dict(family=_BODY, size=11, color=C["muted"])),
                    thickness=12,
                ),
            ),
            margin=dict(l=12, r=12, t=96, b=12),
        ),
        data=dict(
            bar=[go.Bar(marker=dict(line=dict(width=0)))],
            scatter=[go.Scatter(line=dict(width=2))],
            heatmap=[go.Heatmap(colorscale=SEQUENTIAL_SCALE)],
        ),
    )
    pio.templates[TEMPLATE_NAME] = template
    pio.templates.default = TEMPLATE_NAME
    px.defaults.template = TEMPLATE_NAME
    px.defaults.color_discrete_sequence = SERIES
    px.defaults.color_continuous_scale = SEQUENTIAL_SCALE


def _finalize(fig, title_wrap: int | None):
    """Explicit backgrounds + wrapped long title (shared by direct and cached charts)."""
    import textwrap

    # Explicit layout colours: Streamlit's front end otherwise paints the plot
    # area with the app's secondary background even when theme=None.
    fig.update_layout(paper_bgcolor=C["surface"], plot_bgcolor=C["surface"])
    title = fig.layout.title.text
    if title_wrap and title and len(title) > title_wrap:
        lines = textwrap.wrap(title, title_wrap)
        fig.update_layout(title_text="<br>".join(lines), margin_t=96 + 20 * (len(lines) - 1))
    return fig


def show_chart(fig, *, key: str | None = None, title_wrap: int | None = None) -> None:
    """Render a Plotly figure with our template, not Streamlit's theme overlay.

    ``fig`` is a ``go.Figure`` or a finished figure dict from ``cached_figure``.
    title_wrap: break a long title onto lines of at most this many characters
    (for charts sharing a row), so it never runs under the legend.
    """
    import streamlit as st

    spec = fig if isinstance(fig, dict) else _finalize(fig, title_wrap)
    st.plotly_chart(spec, theme=None, width="stretch", config=PLOTLY_CONFIG, key=key)


def cached_figure(title_wrap: int | None = None, max_entries: int = 64):
    """Memoise a figure builder on its (hashable) inputs and return the finished
    figure as a dict, so reruns skip Plotly's per-property validation. The figure
    itself is identical to building it directly; pass the dict to ``show_chart``."""
    import functools

    import streamlit as st

    def decorate(builder):
        def build(*args, **kwargs):
            register_plotly_theme()
            return _finalize(builder(*args, **kwargs), title_wrap).to_dict()

        # A distinct identity per builder, so each gets its own cache.
        build.__module__ = builder.__module__
        build.__name__ = builder.__name__
        build.__qualname__ = f"{builder.__qualname__}.figure"
        return functools.wraps(builder)(st.cache_data(show_spinner=False, max_entries=max_entries)(build))

    return decorate


# --- Matplotlib (evidence PNGs) ------------------------------------------------

def apply_mpl_style() -> None:
    """Palette, grid and type for every Matplotlib figure that follows."""
    import logging

    import matplotlib as mpl
    from cycler import cycler

    # Plex is preferred when installed; DejaVu Sans keeps Cyrillic if it is not.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    mpl.rcParams.update({
        "figure.facecolor": C["surface"],
        "savefig.facecolor": C["surface"],
        "axes.facecolor": C["surface"],
        "axes.edgecolor": C["rule"],
        "axes.linewidth": 1.2,
        "axes.labelcolor": C["muted"],
        "axes.titlecolor": C["ink"],
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=SERIES),
        "grid.color": C["bar"],
        "grid.linewidth": 0.9,
        "grid.linestyle": "-",
        "grid.alpha": 1.0,
        "xtick.color": C["ink"],
        "ytick.color": C["ink"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": C["ink"],
        "legend.frameon": False,
        "legend.fontsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["IBM Plex Sans", "PT Sans", "DejaVu Sans"],
        "font.monospace": ["IBM Plex Mono", "JetBrains Mono", "DejaVu Sans Mono"],
    })


def mpl_sequential_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "circular_seq", [(stop, color) for stop, color in SEQUENTIAL_SCALE]
    )
