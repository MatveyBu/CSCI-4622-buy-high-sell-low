"""Shared figure style, sized for 16:9 presentation slides.

Colors come from a colorblind-validated categorical palette, used in fixed slot
order. A feature group or model keeps the same color in every figure.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"

GROUP_COLORS = {"Own stock": BLUE, "US market": ORANGE, "International": AQUA, "Regime": YELLOW}
FEATURE_SET_COLORS = {"own": BLUE, "own_us": ORANGE, "own_us_intl": AQUA, "all": YELLOW}
FEATURE_SET_LABELS = {"own": "Own stock", "own_us": "+ US market",
                      "own_us_intl": "+ International", "all": "+ Regime"}
MODEL_COLORS = {"logreg": BLUE, "adaboost": ORANGE}
MODEL_LABELS = {"logreg": "Logistic regression", "adaboost": "AdaBoost"}

SLIDE_SIZE = (11, 6.2)

INDEX_SHORT = {"NYA": "NYSE", "IXIC": "Nasdaq", "GSPTSE": "TSX", "GDAXI": "DAX", "N225": "Nikkei",
               "HSI": "Hang Seng", "SSMI": "SMI", "N100": "Euronext 100", "KS11": "KOSPI"}
OWN_NAMES = {
    "ret_1d": "1-day return", "ret_5d": "5-day return", "ret_20d": "20-day return",
    "ma20_ratio": "Price vs 20-day MA", "ma50_ratio": "Price vs 50-day MA",
    "ma200_ratio": "Price vs 200-day MA", "vol_20d": "20-day volatility",
    "volume_ratio_20d": "Volume vs 20-day avg",
    "mkt_vol_20d": "NYSE 20-day volatility", "mkt_bull": "Bull market flag",
    "global_vol_20d": "Global volatility", "global_dispersion_1d": "Cross-market dispersion",
}


def pretty_feature(name):
    """Readable label for a feature column, e.g. HSI_ret_5d -> 'Hang Seng 5-day return'."""
    if name in OWN_NAMES:
        return OWN_NAMES[name]
    idx, _, window = name.rpartition("_ret_")
    if idx in INDEX_SHORT:
        return f"{INDEX_SHORT[idx]} {window.replace('d', '-day')} return"
    return name

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def new_figure(**kwargs):
    kwargs.setdefault("figsize", SLIDE_SIZE)
    return plt.subplots(**kwargs)


def style_axes(ax, title=None, ylabel=None, xlabel=None, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    if title:
        ax.set_title(title, loc="left", color=INK, pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2)
    ax.tick_params(colors=INK_2, length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def legend(ax, **kwargs):
    kwargs.setdefault("frameon", False)
    kwargs.setdefault("labelcolor", INK_2)
    return ax.legend(**kwargs)


def patch_legend(ax, items, **kwargs):
    """Legend of colored swatches from {label: color}."""
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=color, label=label) for label, color in items.items()]
    return legend(ax, handles=handles, **kwargs)


def save(fig, path, layout=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    if layout and not fig.get_layout_engine():
        fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  wrote {path.name}")
