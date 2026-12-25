"""Shared publication-grade plotting utilities for LD-PI-DeepONet (Gap 3).

Modeled on Nature / Elsevier 3p (6.50 in textwidth) visual architecture:
- Exact 6.50 in width, Times New Roman + STIX math in pure black (#000000)
- TrueType PDF font embedding (pdf.fonttype = 42, ps.fonttype = 42)
- White-haloed focal curves (pe.Stroke) and hollow Monte Carlo / SuS markers
- Perceptual sapphire-to-ice colormap for quasi-potential landscapes
- Ice-blue tail-regime shading (#EFF4F8), opaque white-card insets,
  log-log slope triangles, double-arrow gain brackets, and overlap auditing
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

SKILL_SCRIPTS = Path(r"C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")
if SKILL_SCRIPTS.exists() and str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

import pub_style  # noqa: E402

BLACK = "#000000"
PAPER_WIDTH_IN = 6.50

# Subtle structural tints (high contrast under #000000 ink & colorblind-safe mineral curves)
TAIL_BAND_COLOR = "#EDF6F3"
TARGET_BAND_COLOR = "#E2F2EC"
ALT_ROW_COLOR = "#F7F9FA"
CORRIDOR_TINT = "#F5FAF8"
EXTERIOR_SHADE = "#F3F6F9"
FAIL_ZONE_TINT = "#FCEEE8"
WALL_COLOR = "#5A6B7C"
SUS_BAND_FILL = "#FAF0D7"
SUS_BAND_EDGE = "#B68329"

# High-contrast, colorblind-safe, archival museum-mineral styles (zero low-contrast yellow)
METHOD_STYLES: dict[str, dict[str, Any]] = {
    "ld_full": {
        "label": "LD-Full (Ours)",
        "color": "#207C70",
        "ls": "-",
        "lw": 2.30,
        "marker": "*",
        "ms": 6.8,
        "zorder": 9,
        "halo": True,
    },
    "ld_warmup": {
        "label": "LD-Warmup",
        "color": "#4FA895",
        "ls": "-.",
        "lw": 1.55,
        "marker": "P",
        "ms": 4.2,
        "zorder": 7,
        "halo": False,
    },
    "score_logpde_hardbc": {
        "label": "Log-PDE-HardBC",
        "color": "#225F88",
        "ls": (0, (4.8, 1.4, 1.1, 1.4)),
        "lw": 1.45,
        "marker": "<",
        "ms": 4.2,
        "zorder": 7,
        "halo": False,
    },
    "piratenet_hjb_hardbc": {
        "label": "PirateNet-HardBC",
        "color": "#3B7EA1",
        "ls": (0, (5.2, 1.8)),
        "lw": 1.40,
        "marker": ">",
        "ms": 4.1,
        "zorder": 6,
        "halo": False,
    },
    "score_logpde": {
        "label": "Log-PDE",
        "color": "#2B3440",
        "ls": (0, (1.4, 1.3)),
        "lw": 1.40,
        "marker": "X",
        "ms": 4.0,
        "zorder": 6,
        "halo": False,
    },
    "ce_hjb": {
        "label": "CE-HJB",
        "color": "#7A6A1E",
        "ls": (0, (4.2, 1.4, 1.1, 1.4)),
        "lw": 1.30,
        "marker": "p",
        "ms": 4.0,
        "zorder": 5,
        "halo": False,
    },
    "hjb_donis": {
        "label": "HJB+DONIS",
        "color": "#2D7A3E",
        "ls": (0, (3.6, 1.2, 1.0, 1.2)),
        "lw": 1.30,
        "marker": "^",
        "ms": 4.0,
        "zorder": 5,
        "halo": False,
    },
    "deepokan_hjb": {
        "label": "Cheby-DeepOKAN",
        "color": "#9E2A2B",
        "ls": (0, (1.6, 1.4)),
        "lw": 1.30,
        "marker": "h",
        "ms": 4.1,
        "zorder": 5,
        "halo": False,
    },
    "mv_deeponet": {
        "label": "MV-DONet",
        "color": "#9E7324",
        "ls": (0, (4.0, 1.6)),
        "lw": 1.35,
        "marker": "D",
        "ms": 3.8,
        "zorder": 5,
        "halo": False,
    },
    "piratenet_hjb": {
        "label": "PirateNet-HJB",
        "color": "#5E4B8B",
        "ls": (0, (2.4, 1.3)),
        "lw": 1.25,
        "marker": "v",
        "ms": 3.9,
        "zorder": 4,
        "halo": False,
    },
    "donis_bke": {
        "label": "DONIS",
        "color": "#B6502D",
        "ls": (0, (4.4, 1.6)),
        "lw": 1.35,
        "marker": "s",
        "ms": 3.8,
        "zorder": 4,
        "halo": False,
    },
    "fipinns_bke": {
        "label": "FI-PINNs",
        "color": "#842B59",
        "ls": (0, (3.2, 1.3, 1.0, 1.3)),
        "lw": 1.30,
        "marker": "P",
        "ms": 3.9,
        "zorder": 4,
        "halo": False,
    },
    "piratenet_bke": {
        "label": "PirateNet-BKE",
        "color": "#B86B92",
        "ls": (0, (1.2, 1.4)),
        "lw": 1.25,
        "marker": "v",
        "ms": 3.8,
        "zorder": 3,
        "halo": False,
    },
    "vanilla_bke": {
        "label": "Vanilla BKE",
        "color": "#737C83",
        "ls": (0, (1.2, 1.4)),
        "lw": 1.25,
        "marker": "o",
        "ms": 3.8,
        "zorder": 3,
        "halo": False,
    },
    "data_driven": {
        "label": "Data-Driven",
        "color": "#475569",
        "ls": (0, (1.2, 1.4)),
        "lw": 1.25,
        "marker": "X",
        "ms": 3.8,
        "zorder": 3,
        "halo": False,
    },
    "reference": {
        "label": "Reference",
        "color": BLACK,
        "ls": (0, (1.25, 1.45)),
        "lw": 1.75,
        "marker": None,
        "ms": 0.0,
        "zorder": 10,
        "halo": False,
    },
}


def apply_gap3_rc() -> None:
    """Enforce crisp Nature / Elsevier 3p typography in Times New Roman & #000000 black."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.6,
        "text.color": BLACK,
        "axes.labelcolor": BLACK,
        "axes.edgecolor": BLACK,
        "xtick.color": BLACK,
        "ytick.color": BLACK,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.9,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.3,
        "legend.labelcolor": BLACK,
        "axes.linewidth": 0.58,
        "xtick.major.width": 0.52,
        "ytick.major.width": 0.52,
        "xtick.minor.width": 0.40,
        "ytick.minor.width": 0.40,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E2E6E8",
        "grid.alpha": 0.85,
        "grid.linewidth": 0.42,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def make_gap3_figure(
    aspect: float,
    width_in: float = PAPER_WIDTH_IN,
    style_fn: Any = None,
) -> tuple[plt.Figure, dict[str, str]]:
    """Create a 6.50 in publication canvas cleanly cleared for custom GridSpec layouts."""
    fn = style_fn if style_fn is not None else pub_style.apply_pub_style
    fig, axes, pal = fn(
        "nature", cols=2, nrows=1, ncols=1, aspect=aspect
    )
    apply_gap3_rc()
    fig.set_size_inches(width_in, width_in * aspect)
    fig.set_constrained_layout(False)
    for ax in np.atleast_1d(axes).ravel():
        ax.remove()
    pal = dict(pal)
    pal.update({
        "blue": "#1B4F72",      # Focal LD-PI-DeepONet / LD Tube / LD+IS (mteal)
        "vermilion": "#8C3B2B", # Muted rust contrast / DONIS / Autograd / -b_th (morange)
        "green": "#4A6572",     # Muted slate secondary (mblue)
        "sky": "#4A7A96",       # Mid slate-blue (LD-Warmup / STDE K=4)
        "orange": "#444444",    # Charcoal (AMS / Subset Sim. / Exact, mamber)
        "purple": "#555555",    # Medium charcoal (FI-PINNs / VarGrad-SOC, mrose)
        "gray": "#666666",      # Neutral grey (mgrey)
    })
    return fig, pal


def make_potential_cmap() -> mcolors.LinearSegmentedColormap:
    """Perceptual Prussian-slate-to-pearl sequential colormap for quasi-potential maps V(x,t).

    High basin quasi-potential reads in rich deep Prussian indigo while V -> 0 near absorbing
    boundaries transitions smoothly to luminous pale pearl, maintaining strong contrast
    with dotted black isolines and Venetian terracotta escape trajectories.
    """
    stops = [
        "#FFFFFF",
        "#F1F7FB",
        "#DAE8F4",
        "#B7D2E8",
        "#88B4D8",
        "#5A8FBE",
        "#346C9E",
        "#215183",
        "#163B68",
    ]
    return mcolors.LinearSegmentedColormap.from_list("gap3_sapphire_ice", stops, N=256)


def add_panel_tag(
    ax: plt.Axes,
    letter: str = "a",
    x: float = -0.16,
    y: float = 1.05,
    fontsize: float = 9.5,
) -> None:
    """Place lowercase bold Nature panel tag cleanly above top-left corner."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontfamily="Times New Roman",
        fontweight="bold",
        color=BLACK,
        va="bottom",
        ha="left",
        clip_on=False,
    )


def add_panel_header(
    ax: plt.Axes,
    letter: str,
    title: str,
    x_left: float = -0.16,
    x_right: float = 1.00,
    y_text: float = 1.060,
    y_rule: float = 1.022,
    fontsize: float = 7.9,
) -> None:
    """Place unified '(a) Title' panel header with thin horizontal hairline rule matching TikZ Figs 1-5/10/11/14/16."""
    ax.text(
        x_left, y_text, f"({letter}) {title}",
        transform=ax.transAxes,
        fontsize=fontsize,
        fontfamily="Times New Roman",
        fontweight="bold",
        color=BLACK,
        va="bottom",
        ha="left",
        clip_on=False,
    )
    ax.plot(
        [x_left, x_right], [y_rule, y_rule],
        transform=ax.transAxes,
        color="#B8C0C7",
        lw=0.48,
        ls="-",
        clip_on=False,
        zorder=2,
    )


def plot_halo_curve(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    ls: Any = "-",
    lw: float = 1.5,
    marker: str | None = None,
    ms: float = 4.2,
    markevery: Any = None,
    label: str | None = None,
    zorder: int = 5,
    halo: bool = False,
    halo_extra: float = 1.35,
    alpha: float = 1.0,
) -> plt.Line2D:
    """Plot a curve with optional white underlay halo (keeping legend icons clean)."""
    if halo:
        ax.plot(
            x, y,
            color="white",
            linestyle="-",
            linewidth=lw + halo_extra,
            alpha=0.92,
            zorder=zorder - 0.15,
        )
    kw: dict[str, Any] = {
        "color": color,
        "linestyle": ls,
        "linewidth": lw,
        "alpha": alpha,
        "zorder": zorder,
    }
    if label is not None:
        kw["label"] = label
    if marker is not None:
        kw["marker"] = marker
        kw["markersize"] = ms
        kw["markeredgecolor"] = "white"
        kw["markeredgewidth"] = 0.50 if halo else 0.32
        if markevery is not None:
            kw["markevery"] = markevery
    (line,) = ax.plot(x, y, **kw)
    return line


def plot_mc_markers(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    label: str | None = None,
    color: str = "#1B7837",
    marker: str = "o",
    ms: float = 3.8,
    zorder: int = 10,
) -> plt.Line2D:
    """Overlay hollow forest-green ground-truth markers cleanly above curves."""
    kw: dict[str, Any] = {
        "marker": marker,
        "linestyle": "none",
        "color": color,
        "markersize": ms,
        "markerfacecolor": "white",
        "markeredgewidth": 0.95,
        "zorder": zorder,
    }
    if label is not None:
        kw["label"] = label
    return ax.plot(x, y, **kw)[0]


def shade_tail_regime(
    ax: plt.Axes,
    axis: str = "x",
    low: float = -6.0,
    high: float = -4.0,
    color: str = TAIL_BAND_COLOR,
    wall: float | None = None,
    alpha: float = 0.90,
) -> None:
    """Apply subtle ice-blue background tint to rare-tail or target zones."""
    if axis == "x":
        ax.axvspan(low, high, color=color, alpha=alpha, zorder=0, lw=0)
        if wall is not None:
            ax.axvline(wall, color=WALL_COLOR, ls="--", lw=0.75, alpha=0.70, zorder=1)
    else:
        ax.axhspan(low, high, color=color, alpha=alpha, zorder=0, lw=0)
        if wall is not None:
            ax.axhline(wall, color=WALL_COLOR, ls="--", lw=0.75, alpha=0.70, zorder=1)


def style_inset_card(
    ax_in: plt.Axes,
    border_color: str = "#94A3B8",
    lw: float = 0.65,
    alpha: float = 0.97,
) -> None:
    """Turn an embedded inset axis into a crisp, opaque white card with zero bleed-through."""
    ax_in.set_facecolor("#FFFFFF")
    ax_in.patch.set_alpha(alpha)
    for sp in ("top", "right", "bottom", "left"):
        ax_in.spines[sp].set_visible(True)
        ax_in.spines[sp].set_color(border_color)
        ax_in.spines[sp].set_linewidth(lw)
    ax_in.set_zorder(20)


def add_callout(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float],
    xytext: tuple[float, float] | None = None,
    arrow: bool = True,
    fontsize: float = 6.3,
    bold: bool = False,
    ha: str = "left",
    va: str = "center",
    rad: float = 0.0,
    border: bool = False,
    box_alpha: float = 0.93,
    arrow_color: str = BLACK,
    zorder: int = 12,
) -> None:
    """Annotate quantitative insight in black Times New Roman with white pill halo."""
    bbox = {
        "boxstyle": "round,pad=0.20,rounding_size=0.05",
        "facecolor": "white",
        "edgecolor": "#8C99A6" if border else "none",
        "linewidth": 0.52 if border else 0.0,
        "alpha": box_alpha,
    }
    if not arrow or xytext is None:
        pos = xy if xytext is None else xytext
        ax.text(
            pos[0], pos[1], text,
            fontsize=fontsize,
            fontfamily="Times New Roman",
            fontweight="bold" if bold else "normal",
            color=BLACK,
            ha=ha, va=va,
            bbox=bbox,
            zorder=zorder,
        )
        return
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        fontsize=fontsize,
        fontfamily="Times New Roman",
        fontweight="bold" if bold else "normal",
        color=BLACK,
        ha=ha, va=va,
        bbox=bbox,
        arrowprops={
            "arrowstyle": "-|>,head_length=0.32,head_width=0.16",
            "color": arrow_color,
            "lw": 0.70,
            "connectionstyle": f"arc3,rad={rad}",
            "shrinkA": 1.5,
            "shrinkB": 1.5,
        },
        zorder=zorder,
    )


def add_double_arrow_bracket(
    ax: plt.Axes,
    xy1: tuple[float, float],
    xy2: tuple[float, float],
    text: str,
    text_pos: tuple[float, float],
    fontsize: float = 6.3,
    bold: bool = True,
    ha: str = "center",
    va: str = "center",
    border: bool = False,
) -> None:
    """Draw crisp <-> comparison arrow between two values with centered badge."""
    ax.annotate(
        "",
        xy=xy2,
        xytext=xy1,
        arrowprops={
            "arrowstyle": "<->,head_length=0.35,head_width=0.18",
            "color": BLACK,
            "lw": 0.88,
            "shrinkA": 1.5,
            "shrinkB": 1.5,
        },
        zorder=11,
    )
    ax.text(
        text_pos[0], text_pos[1], text,
        fontsize=fontsize,
        fontfamily="Times New Roman",
        fontweight="bold" if bold else "normal",
        color=BLACK,
        ha=ha, va=va,
        bbox={
            "boxstyle": "round,pad=0.20,rounding_size=0.05",
            "facecolor": "white",
            "edgecolor": "#8C99A6" if border else "none",
            "linewidth": 0.52 if border else 0.0,
            "alpha": 0.96,
        },
        zorder=12,
    )


def add_loglog_slope_triangle(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y0: float,
    power: float,
    label: str,
    label_above: bool = True,
    fontsize: float = 6.3,
) -> None:
    """Draw a reference power-law slope triangle on a log-log axis."""
    y1 = y0 * ((x1 / x0) ** power)
    if (power >= 0 and label_above) or (power < 0 and not label_above):
        pts_x = [x0, x0, x1, x0]
        pts_y = [y0, y1, y1, y0]
        tx = math.sqrt(x0 * x1)
        ty = y1 * 1.13 if power >= 0 else y1 * 0.78
        va = "bottom" if power >= 0 else "top"
        ha = "center"
    else:
        pts_x = [x0, x1, x1, x0]
        pts_y = [y0, y0, y1, y0]
        if power < 0 and label_above:
            tx = math.sqrt(x0 * x1)
            ty = y0 * 1.15
            va = "bottom"
            ha = "center"
        else:
            tx = x1 * 1.05
            ty = math.sqrt(y0 * y1)
            va = "center"
            ha = "left"
    ax.plot(pts_x, pts_y, color=BLACK, lw=0.78, ls="-", zorder=10)
    ax.text(
        tx, ty, label,
        fontsize=fontsize,
        fontfamily="Times New Roman",
        color=BLACK,
        ha=ha, va=va,
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.92},
        zorder=11,
    )


def assert_zero_overlaps(
    fig: plt.Figure,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
    min_pad_px: float = 2.0,
) -> None:
    """Programmatically verify zero text-to-text collisions and clean card containment."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_bboxes = [(rec, rec["text"].get_window_extent(renderer=renderer)) for rec in text_records]
    errors: list[str] = []

    for i in range(len(text_bboxes)):
        rec_i, bb_i = text_bboxes[i]
        for j in range(i + 1, len(text_bboxes)):
            rec_j, bb_j = text_bboxes[j]
            if bb_i.overlaps(bb_j):
                errors.append(
                    f"OVERLAP: {rec_i['label']!r} ({bb_i.bounds}) vs {rec_j['label']!r} ({bb_j.bounds})"
                )

    box_map = {rec["id"]: rec["patch"].get_window_extent(renderer=renderer) for rec in box_records}
    for rec, tbb in text_bboxes:
        pid = rec.get("parent_box")
        if pid is None:
            continue
        if pid not in box_map:
            errors.append(f"UNKNOWN_BOX: {pid!r} for {rec['label']!r}")
            continue
        pbb = box_map[pid]
        margins = (tbb.x0 - pbb.x0, pbb.x1 - tbb.x1, tbb.y0 - pbb.y0, pbb.y1 - tbb.y1)
        if min(margins) < min_pad_px:
            errors.append(
                f"MARGIN<{min_pad_px}: {rec['label']!r} in {pid!r}: "
                f"L={margins[0]:.1f}, R={margins[1]:.1f}, B={margins[2]:.1f}, T={margins[3]:.1f}"
            )

    if errors:
        raise RuntimeError("Diagram layout checks failed:\n  " + "\n  ".join(errors))


def kde_1d(samples: np.ndarray, grid: np.ndarray, min_bw: float = 0.03) -> np.ndarray:
    """Silverman Gaussian kernel density estimate in pure numpy."""
    s = np.asarray(samples, dtype=float)
    n = len(s)
    if n < 2:
        return np.zeros_like(grid)
    sd = float(np.std(s))
    iqr = float(np.percentile(s, 75) - np.percentile(s, 25))
    sig = min(sd, iqr / 1.34) if iqr > 1e-8 else sd
    h = max(0.9 * sig * (n ** (-0.2)), min_bw)
    diff = (grid[:, None] - s[None, :]) / h
    return np.mean(np.exp(-0.5 * diff ** 2), axis=1) / (h * np.sqrt(2.0 * np.pi))


def kde_2d(
    pts: np.ndarray,
    xg: np.ndarray,
    yg: np.ndarray,
    min_hx: float = 0.08,
    min_hy: float = 0.08,
) -> np.ndarray:
    """2D Gaussian kernel density estimate on meshgrid (xg, yg) in pure numpy."""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    if n < 5:
        return np.zeros_like(xg)
    hx = max(0.9 * float(np.std(p[:, 0])) * (n ** (-1.0 / 6.0)), min_hx)
    hy = max(0.9 * float(np.std(p[:, 1])) * (n ** (-1.0 / 6.0)), min_hy)
    dx = (xg[..., None] - p[:, 0]) / hx
    dy = (yg[..., None] - p[:, 1]) / hy
    return np.mean(np.exp(-0.5 * (dx ** 2 + dy ** 2)), axis=-1) / (2.0 * np.pi * hx * hy)


def draw_inset_backdrop(
    ax_parent: plt.Axes,
    bbox: list[float],
    pad_left: float = 0.135,
    pad_right: float = 0.018,
    pad_bottom: float = 0.082,
    pad_top: float = 0.058,
    border_color: str = "#8C99A6",
    lw: float = 0.58,
    zorder: int = 18,
) -> None:
    """Draw a 100% opaque white card behind an inset axes and its labels/title."""
    from matplotlib.patches import FancyBboxPatch
    x0, y0, w, h = bbox
    card = FancyBboxPatch(
        (x0 - pad_left, y0 - pad_bottom),
        w + pad_left + pad_right,
        h + pad_bottom + pad_top,
        boxstyle="round,pad=0.0,rounding_size=0.010",
        transform=ax_parent.transAxes,
        facecolor="#FFFFFF",
        edgecolor=border_color,
        linewidth=lw,
        zorder=zorder,
    )
    ax_parent.add_patch(card)


def draw_tail_residual_inset(
    ax_parent: plt.Axes,
    p_true: np.ndarray,
    plot_data: Any,
    specs: list[tuple[str, str, str]],
    xlim: tuple[float, float] = (-0.75, 0.22),
    bbox: list[float] | None = None,
    seed: int = 17,
) -> None:
    """Embed opaque horizontal median + IQR log-residual card on [1e-6, 1e-4] probes."""
    mask = (p_true >= 1e-6) & (p_true <= 1e-4)
    if int(mask.sum()) < 5:
        return
    lt = np.log10(p_true[mask])
    use_bbox = bbox or [0.54, 0.115, 0.42, 0.295]
    draw_inset_backdrop(
        ax_parent, use_bbox,
        pad_left=0.145, pad_right=0.015, pad_bottom=0.108, pad_top=0.058,
    )
    ax_ins = ax_parent.inset_axes(use_bbox)
    ax_ins.set_facecolor("#FFFFFF")
    ax_ins.patch.set_alpha(1.0)
    ax_ins.set_zorder(20)
    for sp in ("top", "right", "left"):
        ax_ins.spines[sp].set_visible(False)
    ax_ins.spines["bottom"].set_visible(True)
    ax_ins.spines["bottom"].set_linewidth(0.55)
    ax_ins.spines["bottom"].set_color(BLACK)
    ax_ins.axvline(0.0, color=BLACK, ls="--", lw=0.70, zorder=2)

    y_vals = np.arange(len(specs))[::-1]
    rng = np.random.default_rng(seed)
    for row_i, (k, _, col) in enumerate(specs):
        if k not in plot_data:
            continue
        yy = float(y_vals[row_i])
        err = np.log10(np.clip(plot_data[k][mask], 1e-12, 1.0)) - lt
        q25, q50, q75 = np.percentile(err, [25, 50, 75])
        err_in = err[(err >= xlim[0]) & (err <= xlim[1])]
        sub = err_in if len(err_in) <= 80 else err_in[rng.choice(len(err_in), 80, replace=False)]
        jy = yy + rng.uniform(-0.18, 0.18, size=len(sub))
        ax_ins.scatter(sub, jy, s=4.2, color=col, alpha=0.30, linewidths=0.0, zorder=3)
        ax_ins.plot([q25, q75], [yy, yy], color=col, ls="-", lw=2.3, solid_capstyle="round", zorder=5)
        ax_ins.scatter([q50], [yy], s=19, color=col, edgecolors="white", linewidths=0.45, zorder=6)

    ax_ins.set_xlim(*xlim)
    ax_ins.set_ylim(-0.58, len(specs) - 0.42)
    ax_ins.set_yticks(y_vals)
    ax_ins.set_yticklabels([s[1] for s in specs], fontsize=5.2, color=BLACK, fontfamily="Times New Roman")
    ax_ins.tick_params(axis="x", labelsize=5.2, length=2.0, width=0.50, pad=1.2, colors=BLACK)
    ax_ins.tick_params(axis="y", length=0.0, pad=2.0)
    ax_ins.set_xlabel(r"Tail $\Delta\log_{10} P_f$", fontsize=5.4, labelpad=1.2, color=BLACK)
    ax_ins.set_title("Tail Residual IQR", fontsize=5.8, fontweight="bold", pad=2.2, color=BLACK)


def save_figure(fig: plt.Figure, out_base: str | Path) -> tuple[str, str]:
    """Save figure as dual vector PDF (TrueType 42) + 300-DPI PNG via pub_style."""
    return pub_style.save_pub_figure(fig, str(out_base))


def render_tail_accuracy_tikz(
    *,
    stem: str,
    bench_tag: str,
    plot_data: Any,
    metrics: dict[str, Any],
    out_dir: Path,
    series_specs: list[tuple[str, str, str]],
    inset_specs: list[tuple[str, str]],
    inset_xlim: tuple[float, float],
    parity_xlabel: str,
    lre_xlabel: str,
    parity_ylim: tuple[float, float] = (-7.35, 0.45),
    parity_yticks: tuple[int, ...] = (-6, -4, -2, 0),
    lre_ylim: tuple[float, float] = (0.011, 15.0),
    lre_yticks: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
    lre_yticklabels: tuple[str, ...] = ("$10^{-2}$", "$10^{-1}$", "$10^{0}$", "$10^{1}$"),
    tail_callout_y: float = -2.75,
    zero_floor_callout: bool = False,
    ratio_style: str = "bracket",
    exclude_warmup_from_best: bool = True,
    inset_seed: int = 17,
    height_cm: float = 7.78,
) -> tuple[Path, Path]:
    """Compile a native LaTeX TikZ/PGFPlots 2-panel tail-parity + stratified-LRE figure."""
    import plot_paper_schematics as pps  # noqa: E402

    tikz_styles: dict[str, tuple[str, str, str, str, str]] = {
        # mkey -> (tikz_color, pgf_line_style, pgf_mark, mark_fill, legend_dash_opt)
        "data_driven": ("mslate", "dotted,line width=0.90pt", "x", "none", "dotted"),
        "deepokan_hjb": ("mbrick", "densely dotted,line width=0.92pt", "otimes*", "white", "densely dotted"),
        "vanilla_bke": ("mgrey", "dotted,line width=0.92pt", "o", "white", "dotted"),
        "piratenet_bke": ("mmauve", "dotted,line width=0.90pt", "triangle", "white", "dotted"),
        "piratenet_hjb_hardbc": ("mroyal", "dashed,line width=0.98pt", "triangle*", "white", "dashed"),
        "score_logpde_hardbc": ("mblue", "dashdotted,line width=1.02pt", "square*", "white", "dashdotted"),
        "fipinns_bke": ("mrose", "dashdotted,line width=0.95pt", "diamond", "white", "dashdotted"),
        "donis_bke": ("morange", "dashed,line width=0.98pt", "square", "white", "dashed"),
        "mv_deeponet": ("mamber", "densely dashed,line width=0.95pt", "diamond*", "white", "densely dashed"),
        "ce_hjb": ("molive", "dashdotdotted,line width=0.95pt", "pentagon", "white", "dashdotted"),
        "score_logpde": ("mchar", "densely dotted,line width=0.98pt", "+", "none", "densely dotted"),
        "hjb_donis": ("mforest", "dashdotted,line width=0.95pt", "star", "none", "dashdotted"),
        "ld_warmup": ("msea", "dashdotted,line width=1.08pt", "oplus*", "white", "dashdotted"),
        "ld_full": ("mteal", "solid,line width=1.65pt", "pentagon*", "white", "solid"),
    }

    def _stratified_thin(
        lx: np.ndarray,
        ly: np.ndarray,
        n_target: int,
        seed_off: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(lx) <= n_target:
            return lx, ly
        rng = np.random.default_rng(101 + seed_off)
        edges = np.linspace(-6.15, 0.05, 13)
        chosen: list[int] = []
        per_bin = max(4, n_target // (len(edges) - 1))
        for b0, b1 in zip(edges[:-1], edges[1:]):
            in_b = np.where((lx >= b0) & (lx < b1 + (0.2 if b1 > 0.0 else 0.0)))[0]
            if len(in_b) == 0:
                continue
            if len(in_b) <= per_bin:
                chosen.extend(in_b.tolist())
            else:
                # Preserve lowest & highest predictions per decade bin so scatter envelope stays exact
                lo_i = int(in_b[np.argmin(ly[in_b])])
                hi_i = int(in_b[np.argmax(ly[in_b])])
                rem = in_b[(in_b != lo_i) & (in_b != hi_i)]
                pick = rng.choice(rem, size=max(0, per_bin - 2), replace=False)
                chosen.extend([lo_i, hi_i, *pick.tolist()])
        idx = np.unique(np.asarray(chosen, dtype=int))
        return lx[idx], ly[idx]

    p_true = np.asarray(plot_data["pf_true"], dtype=float)
    log_true = np.log10(np.clip(p_true, 1e-12, 1.0))

    # Build top shared legend entries (2 rows) with proportional per-row spacing
    n_items = len(series_specs)
    ncol = 7 if n_items > 12 else 6
    x_left_leg, x_right_leg = (0.30, 16.20) if ncol == 7 else (0.14, 16.36)
    leg_font = r"\fontsize{5.6}{6.5}\selectfont" if ncol == 7 else r"\fontsize{5.9}{6.8}\selectfont"
    char_w = 0.099 if ncol == 7 else 0.110
    leg_cmds: list[str] = []
    rows_idx = [
        list(range(0, min(ncol, n_items))),
        list(range(min(ncol, n_items), n_items)),
    ]
    avail_w = x_right_leg - x_left_leg
    for row_i, idxs in enumerate(rows_idx):
        if not idxs:
            continue
        yc = 7.46 if row_i == 0 else 7.06
        est_widths = [0.40 + char_w * len(series_specs[i][2]) for i in idxs]
        total_est = sum(est_widths)
        n_gaps = max(1, len(idxs) - 1)
        gap = min(0.60 if ncol == 7 else 0.80, max(0.18 if ncol == 7 else 0.28, (avail_w - total_est) / n_gaps))
        row_span = total_est + gap * (len(idxs) - 1)
        xc = x_left_leg + 0.5 * (avail_w - row_span)
        for pos_i, idx_m in enumerate(idxs):
            _, mkey, mlabel = series_specs[idx_m]
            tcol, _, tmk, tfill, tdash = tikz_styles[mkey]
            lw_leg = "1.45pt" if mkey == "ld_full" else "0.95pt"
            ms_leg = "1.95pt" if mkey == "ld_full" else "1.45pt"
            lbl_tex = rf"\textbf{{{mlabel}}}" if mkey == "ld_full" else mlabel
            leg_cmds.append(
                rf"\draw[{tcol},{tdash},line width={lw_leg}] ({xc:.3f}cm,{yc:.3f}cm) -- ({xc + 0.34:.3f}cm,{yc:.3f}cm);"
            )
            mopt = f"mark={tmk},mark size={ms_leg},draw={tcol},line width=0.55pt"
            if tfill != "none":
                mopt += f",fill={tfill}"
            leg_cmds.append(
                rf"\node[inner sep=0pt] at ({xc + 0.17:.3f}cm,{yc:.3f}cm) {{\tikz\draw[{mopt}] plot coordinates {{(0,0)}};}};"
            )
            leg_cmds.append(
                rf"\node[anchor=west,font={leg_font},inner sep=0pt] at ({xc + 0.40:.3f}cm,{yc:.3f}cm) {{{lbl_tex}}};"
            )
            xc += est_widths[pos_i] + gap

    # Panel (a): parity scatter plots
    scatter_cmds: list[str] = []
    for s_idx, (np_key, mkey, _) in enumerate(series_specs):
        if np_key not in plot_data:
            continue
        p_hat = np.clip(np.asarray(plot_data[np_key], dtype=float), 1e-12, 1.0)
        log_hat = np.log10(p_hat)
        n_tgt = 280 if mkey == "ld_full" else 135
        lx_s, ly_s = _stratified_thin(log_true, log_hat, n_tgt, seed_off=s_idx + inset_seed)
        coords = " ".join(f"({x:.3f},{y:.3f})" for x, y in zip(lx_s, ly_s))
        tcol, _, tmk, tfill, _ = tikz_styles[mkey]
        if mkey == "ld_full":
            scatter_cmds.append(
                rf"\addplot[only marks,mark={tmk},mark size=1.78pt,mark options={{draw=white,fill={tcol},line width=0.40pt}},forget plot] coordinates {{{coords}}};"
            )
        else:
            op = "0.38"
            fill_col = tcol if ("*" in tmk or tmk in {"o", "square", "triangle", "diamond", "pentagon"}) else "none"
            if tfill == "white" and "*" not in tmk:
                fill_col = "white"
            elif "*" in tmk:
                fill_col = tcol
            fill_part = f",fill={fill_col},fill opacity={op}" if fill_col != "none" else ",fill=none"
            scatter_cmds.append(
                rf"\addplot[only marks,mark={tmk},mark size=1.18pt,mark options={{draw={tcol},opacity={op}{fill_part},line width=0.38pt}},forget plot] coordinates {{{coords}}};"
            )

    # Compute exact unthinned tail residual statistics for inset
    mask_tail = (p_true >= 1e-6) & (p_true <= 1e-4)
    lt_tail = np.log10(p_true[mask_tail])
    rng_ins = np.random.default_rng(inset_seed)
    n_ins = len(inset_specs)
    ins_cmds: list[str] = []
    ins_ytick_vals: list[str] = []
    ins_ytick_lbls: list[str] = []
    for row_i, (np_key, short_lbl) in enumerate(inset_specs):
        if np_key not in plot_data or int(mask_tail.sum()) < 5:
            continue
        yy = float(n_ins - 1 - row_i)
        ins_ytick_vals.append(f"{int(yy)}")
        ins_ytick_lbls.append(short_lbl)
        mkey = "ld_full" if np_key == "pred_ld_full" else np_key.replace("pred_", "")
        tcol = tikz_styles.get(mkey, ("mgrey",))[0]
        err = np.log10(np.clip(np.asarray(plot_data[np_key][mask_tail], dtype=float), 1e-12, 1.0)) - lt_tail
        q05, q25, q50, q75, q95 = np.percentile(err, [5, 25, 50, 75, 95])
        err_in = err[(err >= inset_xlim[0]) & (err <= inset_xlim[1])]
        sub = err_in if len(err_in) <= 36 else err_in[rng_ins.choice(len(err_in), 36, replace=False)]
        jy = yy + rng_ins.uniform(-0.18, 0.18, size=len(sub))
        pts_j = " ".join(f"({x:.3f},{y:.3f})" for x, y in zip(sub, jy))
        if pts_j:
            ins_cmds.append(
                rf"\addplot[only marks,mark=*,mark size=0.58pt,mark options={{draw={tcol},draw opacity=0.25,fill={tcol},fill opacity=0.38,line width=0.1pt}},forget plot] coordinates {{{pts_j}}};"
            )
        w0, w1 = max(float(q05), inset_xlim[0]), min(float(q95), inset_xlim[1])
        b0, b1 = max(float(q25), inset_xlim[0]), min(float(q75), inset_xlim[1])
        if w1 > w0:
            ins_cmds.append(rf"\draw[{tcol},line width=0.55pt,opacity=0.65] (axis cs:{w0:.4f},{yy:.1f}) -- (axis cs:{w1:.4f},{yy:.1f});")
        if b1 > b0:
            ins_cmds.append(rf"\draw[{tcol},line width=2.20pt,line cap=round] (axis cs:{b0:.4f},{yy:.1f}) -- (axis cs:{b1:.4f},{yy:.1f});")
        if inset_xlim[0] <= q50 <= inset_xlim[1]:
            ins_cmds.append(
                rf"\addplot[only marks,mark=*,mark size=1.45pt,mark options={{draw=white,fill={tcol},line width=0.35pt}},forget plot] coordinates {{({float(q50):.4f},{yy:.1f})}};"
            )

    # Panel (b): Stratified tail LRE curves (computed live from plot_data to stay synced with Fair-Parity & converged refs)
    bands = [
        ("lre_1e-6_1e-5", "$[10^{-6},10^{-5})$"),
        ("lre_1e-5_1e-4", "$[10^{-5},10^{-4})$"),
        ("lre_1e-4_1e-3", "$[10^{-4},10^{-3})$"),
        ("lre_1e-3_1e-1", "$[10^{-3},10^{-1}]$"),
    ]
    band_masks = {
        "lre_1e-6_1e-5": (p_true >= 1e-6) & (p_true < 1e-5),
        "lre_1e-5_1e-4": (p_true >= 1e-5) & (p_true < 1e-4),
        "lre_1e-4_1e-3": (p_true >= 1e-4) & (p_true < 1e-3),
        "lre_1e-3_1e-1": (p_true >= 1e-3) & (p_true <= 1e-1),
    }
    p_true_clip = np.clip(p_true, 1e-12, 1.0)
    log_true_clip = np.log10(p_true_clip)
    tail_sum = metrics["evaluation"]["tail_summary"]
    live_tail_sum: dict[str, dict[str, float]] = {}
    for np_key, mkey, _ in series_specs:
        if np_key in plot_data:
            p_hat_live = np.clip(np.asarray(plot_data[np_key], dtype=float), 1e-12, 1.0)
            lre_live = np.abs(np.log10(p_hat_live) - log_true_clip)
            live_tail_sum[mkey] = {
                bk: float(np.mean(lre_live[bm])) if np.any(bm) else float("nan")
                for bk, bm in band_masks.items()
            }
        elif mkey in tail_sum:
            live_tail_sum[mkey] = {bk: float(tail_sum[mkey].get(bk, np.nan)) for bk, _ in bands}

    lre_cmds: list[str] = []
    for _, mkey, _ in series_specs:
        if mkey not in live_tail_sum:
            continue
        vals = [max(float(live_tail_sum[mkey].get(bk, np.nan)), 1e-4) for bk, _ in bands]
        coords = " ".join(f"({i},{v:.5f})" for i, v in enumerate(vals))
        tcol, lstyle, tmk, tfill, _ = tikz_styles[mkey]
        ms_lre = "2.15pt" if mkey == "ld_full" else "1.45pt"
        if mkey == "ld_full":
            lre_cmds.append(
                rf"\addplot[white,solid,line width=2.90pt,forget plot] coordinates {{{coords}}};"
            )
        mopt_str = f"mark={tmk},mark size={ms_lre},mark options={{solid"
        if tfill != "none":
            mopt_str += f",fill={tfill}"
        mopt_str += "}"
        lre_cmds.append(
            rf"\addplot[{tcol},{lstyle},{mopt_str},forget plot] coordinates {{{coords}}};"
        )

    ld_0 = float(live_tail_sum["ld_full"]["lre_1e-6_1e-5"])
    excluded = {"ld_full", "ld_warmup"} if exclude_warmup_from_best else {"ld_full"}
    best_bl_0 = min(
        float(live_tail_sum[mkey]["lre_1e-6_1e-5"])
        for _, mkey, _ in series_specs
        if mkey not in excluded and mkey in live_tail_sum
    )
    ratio_val = best_bl_0 / ld_0
    ratio_str = f"{ratio_val:.1f}"
    if ratio_style == "callout" or ratio_val < 1.8:
        y_box_call = 0.138 if ratio_style == "callout" else max(best_bl_0 * 2.2, 0.082)
        x_box_call = 0.46 if ratio_style == "callout" else 0.34
        ratio_in_axis_tex = (
            rf"\coordinate (rboxpt) at (axis cs:{x_box_call:.2f},{y_box_call:.4f});"
            rf"\coordinate (rarrpt) at (axis cs:0.06,{ld_0 * 1.12:.5f});"
        )
        ratio_post_axis_tex = (
            rf"\node[draw=none,fill=white,fill opacity=0.90,text opacity=1,"
            rf"align=center,inner sep=1.4pt,font=\fontsize{{6.0}}{{7.0}}\selectfont\bfseries,anchor=west] (rbox) "
            rf"at (rboxpt) {{{ratio_str}$\times$ lower}};"
            rf"\draw[->,>=Latex,black,line width=0.58pt] (rbox.south west) -- (rarrpt);"
        )
    else:
        y_box = 0.155 if lre_ylim[0] >= 0.014 else 0.175
        ratio_in_axis_tex = (
            rf"\draw[mgrey,densely dotted,line width=0.60pt] (axis cs:-0.14,{ld_0:.5f}) -- (axis cs:0.0,{ld_0:.5f});"
            rf"\draw[mgrey,densely dotted,line width=0.60pt] (axis cs:-0.14,{best_bl_0:.5f}) -- (axis cs:0.0,{best_bl_0:.5f});"
            rf"\draw[black,line width=0.52pt] (axis cs:-0.14,{ld_0:.5f}) -- (axis cs:-0.06,{ld_0:.5f});"
            rf"\draw[black,line width=0.52pt] (axis cs:-0.14,{best_bl_0:.5f}) -- (axis cs:-0.06,{best_bl_0:.5f});"
            rf"\draw[<->,>=Latex,black,line width=0.65pt] (axis cs:-0.10,{ld_0 * 1.04:.5f}) -- (axis cs:-0.10,{best_bl_0 * 0.96:.5f});"
            rf"\coordinate (rboxpt) at (axis cs:0.04,{y_box:.4f});"
        )
        ratio_post_axis_tex = (
            rf"\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,"
            rf"align=left,inner sep=1.4pt,font=\fontsize{{6.0}}{{7.0}}\selectfont\bfseries,anchor=west] "
            rf"at (rboxpt) {{{ratio_str}$\times$ lower}};"
        )

    zero_floor_coord_tex = ""
    zero_floor_node_tex = ""
    if zero_floor_callout:
        zero_floor_coord_tex = r"\coordinate (zflpt) at (axis cs:-5.95,-11.20);"
        zero_floor_node_tex = (
            r"\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,"
            r"align=left,inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries,anchor=west] "
            r"at (zflpt) {Zero-hit floor ($10^{-12}$)};"
        )

    inset_xtick_str = (
        "-0.5,0,0.5"
        if (inset_xlim[0] <= -0.5 and inset_xlim[1] >= 0.45)
        else ("-0.6,-0.3,0" if inset_xlim[0] <= -0.6 else "-0.4,-0.2,0,0.2")
    )

    body = r"""
\definecolor{mrose}{HTML}{555555}
\definecolor{msea}{HTML}{4A7A96}
\definecolor{mroyal}{HTML}{5B7083}
\definecolor{mchar}{HTML}{2B3440}
\definecolor{molive}{HTML}{595959}
\definecolor{mforest}{HTML}{404040}
\definecolor{mbrick}{HTML}{6E6E6E}
\definecolor{mmauve}{HTML}{808080}
\definecolor{mslate}{HTML}{4D4D4D}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,@HEIGHT_CM@cm);

% Top shared legend
\draw[black!18,line width=0.35pt] (0.20cm,6.86cm) -- (16.32cm,6.86cm);
@LEGEND_CMDS@

% Clean panel headers
\node[head] at (0.25cm,6.54cm) {(a) Log-probability parity (@BENCH_TAG@)};
\node[head] at (8.58cm,6.54cm) {(b) Stratified tail LRE by regime};

% Panel (a): Parity scatter
\begin{axis}[
  mresult,
  at={(1.54cm,1.22cm)},width=6.34cm,height=4.74cm,
  xmin=-6.2,xmax=0.1,ymin=@PARITY_YMIN@,ymax=@PARITY_YMAX@,
  xtick={-6,-4,-2,0},
  ytick={@PARITY_YTICKS@},
  xlabel={@PARITY_XLABEL@},
  ylabel={Predicted $\log_{10}\hat{P}_f$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
  ylabel style={at={(axis description cs:-0.15,0.5)},anchor=south},
]
\addplot[draw=none,fill=mgrey!12,forget plot] coordinates {
  (-6.2,-6.7) (0.1,-0.4) (0.1,0.6) (-6.2,-5.7)
};
\draw[mgrey!35,line width=0.32pt] (axis cs:-6.2,-5.7) -- (axis cs:0.1,0.6);
\draw[mgrey!35,line width=0.32pt] (axis cs:-6.2,-6.7) -- (axis cs:0.1,-0.4);
\draw[mgrey,dashed,line width=0.58pt] (axis cs:-4.0,@PARITY_YMIN@) -- (axis cs:-4.0,@PARITY_YMAX@);
\draw[black,dashed,line width=0.85pt] (axis cs:-6.2,-6.2) -- (axis cs:0.1,0.1);

@SCATTER_CMDS@
\coordinate (tailpt) at (axis cs:-5.95,@TAIL_CALLOUT_Y@);
@ZERO_FLOOR_COORD_TEX@
\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=left,inner sep=1.4pt,font=\fontsize{6.0}{8.2}\selectfont\bfseries,anchor=west]
  at (tailpt) {Rare tail\\($10^{-6}$--$10^{-4}$)};
@ZERO_FLOOR_NODE_TEX@

% Frameless opaque white mask for Tail Residual IQR inset inside lower-right of Panel (a)
\fill[white,fill opacity=1]
  (4.24cm,1.32cm) rectangle (7.78cm,3.44cm);
\node[font=\fontsize{6.0}{7.0}\selectfont\bfseries,anchor=south] at (6.46cm,3.12cm) {Tail Residual IQR};

\begin{axis}[
  mresult,
  at={(5.42cm,1.94cm)},width=2.22cm,height=1.12cm,
  axis lines*=left,
  y axis line style={draw=none},
  ymajorgrids=false,xmajorgrids=false,
  xmin=@INS_XMIN@,xmax=@INS_XMAX@,ymin=-0.55,ymax=3.55,
  xtick={@INS_XTICKS@},
  ytick={@INS_YTICKS@},
  yticklabels={@INS_YLBLS@},
  ytick style={draw=none},
  tick label style={font=\fontsize{5.6}{6.4}\selectfont},
  label style={font=\fontsize{5.8}{6.7}\selectfont},
  major tick length=1.6pt,
  xlabel={Tail $\Delta\log_{10} P_f$},
  xlabel style={at={(axis description cs:0.5,-0.25)},anchor=north},
]
\draw[black,dashed,line width=0.58pt] (axis cs:0.0,-0.55) -- (axis cs:0.0,3.55);
@INS_CMDS@
\end{axis}

% Panel (b): Stratified LRE across decade bands
\begin{axis}[
  mresult,
  at={(9.74cm,1.22cm)},width=6.26cm,height=4.74cm,
  ymode=log,log basis y=10,
  xmin=-0.24,xmax=3.22,ymin=@LRE_YMIN@,ymax=@LRE_YMAX@,
  xtick={0,1,2,3},
  xticklabels={{$[10^{-6},10^{-5})$},{$[10^{-5},10^{-4})$},{$[10^{-4},10^{-3})$},{$[10^{-3},10^{-1}]$}},
  xticklabel style={font=\fontsize{6.4}{7.4}\selectfont},
  ytick={@LRE_YTICKS@},
  yticklabels={@LRE_YTICKLBLS@},
  xlabel={@LRE_XLABEL@},
  ylabel={Mean Log-Relative Error (LRE)},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
  ylabel style={at={(axis description cs:-0.155,0.5)},anchor=south},
]
\draw[mgrey,dashed,line width=0.58pt] (axis cs:1.50,@LRE_YMIN@) -- (axis cs:1.50,@LRE_YMAX@);
\draw[mgrey,dashed,line width=0.62pt] (axis cs:-0.24,0.10) -- (axis cs:3.22,0.10);
\node[anchor=north east,font=\fontsize{6.0}{7.0}\selectfont\bfseries,fill=none,text opacity=1,inner sep=1.2pt] at (axis cs:3.14,0.092) {0.10 decade};

@LRE_CMDS@
@RATIO_IN_AXIS_TEX@
\end{axis}
@RATIO_POST_AXIS_TEX@

\end{tikzpicture}
\end{document}
"""
    repls = {
        "@HEIGHT_CM@": f"{height_cm:.2f}",
        "@LEGEND_CMDS@": "\n".join(leg_cmds),
        "@BENCH_TAG@": bench_tag,
        "@PARITY_YMIN@": f"{parity_ylim[0]:.2f}",
        "@PARITY_YMAX@": f"{parity_ylim[1]:.2f}",
        "@PARITY_YTICKS@": ",".join(str(y) for y in parity_yticks),
        "@PARITY_XLABEL@": parity_xlabel,
        "@SCATTER_CMDS@": "\n".join(scatter_cmds),
        "@TAIL_CALLOUT_Y@": f"{tail_callout_y:.2f}",
        "@ZERO_FLOOR_COORD_TEX@": zero_floor_coord_tex,
        "@ZERO_FLOOR_NODE_TEX@": zero_floor_node_tex,
        "@INS_XMIN@": f"{inset_xlim[0]:.3f}",
        "@INS_XMAX@": f"{inset_xlim[1]:.3f}",
        "@INS_XTICKS@": inset_xtick_str,
        "@INS_YTICKS@": ",".join(ins_ytick_vals),
        "@INS_YLBLS@": ",".join(f"{{{s}}}" for s in ins_ytick_lbls),
        "@INS_CMDS@": "\n".join(ins_cmds),
        "@LRE_YMIN@": f"{lre_ylim[0]:.4f}",
        "@LRE_YMAX@": f"{lre_ylim[1]:.2f}",
        "@LRE_YTICKS@": ",".join(str(y) for y in lre_yticks),
        "@LRE_YTICKLBLS@": ",".join(f"{{{s}}}" for s in lre_yticklabels),
        "@LRE_XLABEL@": lre_xlabel,
        "@LRE_CMDS@": "\n".join(lre_cmds),
        "@RATIO_IN_AXIS_TEX@": ratio_in_axis_tex,
        "@RATIO_POST_AXIS_TEX@": ratio_post_axis_tex,
    }
    for k, v in repls.items():
        body = body.replace(k, v)

    tex_src = pps._tikz_preamble(height_cm=height_cm) + body
    return pps._compile_tikz_figure(tex_src, stem, out_dir.parent, out_dir)

