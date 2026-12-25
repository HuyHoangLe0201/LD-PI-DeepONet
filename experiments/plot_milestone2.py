"""Generate publication-grade Milestone 2 figures (including Paper Fig. 2) and LaTeX booktabs table."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

STYLE_DIR = Path(r"C:/Users/Le Huy Hoang/.gemini/config/skills/scientific-figures-tables/scripts")
if str(STYLE_DIR) not in sys.path:
    sys.path.insert(0, str(STYLE_DIR))

import fig_utils as fu  # noqa: E402
import pub_style  # type: ignore  # noqa: E402


def _shade_exterior_circle(ax: plt.Axes, r_lim: float, color: str = "#F4F4F4") -> None:
    """Fill subtle exterior mask outside circular boundary ||x||_2 = r_lim."""
    th = np.linspace(0.0, 2.0 * np.pi, 180)
    outer = np.array([[-2.0, -2.0], [2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [-2.0, -2.0]])
    inner = np.column_stack([r_lim * np.cos(th[::-1]), r_lim * np.sin(th[::-1])])
    poly = np.vstack([outer, inner])
    codes = (
        [mpatches.Path.MOVETO]
        + [mpatches.Path.LINETO] * 4
        + [mpatches.Path.MOVETO]
        + [mpatches.Path.LINETO] * (len(inner) - 1)
    )
    patch = mpatches.PathPatch(mpatches.Path(poly, codes), facecolor=color, edgecolor="none", alpha=0.85, zorder=1)
    ax.add_patch(patch)


def _apply_nature_rc() -> None:
    """Enforce crisp Nature-grade rcParams: Times New Roman, #000000 text, outward ticks, subtle grids."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.4,
        "text.color": pub_style.BLACK,
        "axes.labelcolor": pub_style.BLACK,
        "axes.edgecolor": pub_style.BLACK,
        "xtick.color": pub_style.BLACK,
        "ytick.color": pub_style.BLACK,
        "axes.titlesize": 7.8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.7,
        "ytick.labelsize": 6.7,
        "legend.fontsize": 6.1,
        "legend.labelcolor": pub_style.BLACK,
        "axes.linewidth": 0.60,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.minor.width": 0.40,
        "ytick.minor.width": 0.40,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
        "grid.alpha": 0.11,
        "grid.linewidth": 0.35,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.16, y: float = 1.05) -> None:
    """Place lowercase bold Nature panel tag cleanly above top-left corner."""
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=9.0,
        fontfamily="Times New Roman",
        fontweight="bold",
        color=pub_style.BLACK,
        va="bottom",
        ha="left",
        clip_on=False,
    )


def _kde_1d(samples: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Silverman Gaussian KDE in pure numpy."""
    s = np.asarray(samples, dtype=float)
    n = len(s)
    if n < 2:
        return np.zeros_like(grid)
    sd = float(np.std(s))
    iqr = float(np.percentile(s, 75) - np.percentile(s, 25))
    sig = min(sd, iqr / 1.34) if iqr > 1e-8 else sd
    h = max(0.9 * sig * (n ** (-0.2)), 0.03)
    diff = (grid[:, None] - s[None, :]) / h
    return np.mean(np.exp(-0.5 * diff ** 2), axis=1) / (h * np.sqrt(2.0 * np.pi))


def _kde_2d(pts: np.ndarray, xg: np.ndarray, yg: np.ndarray) -> np.ndarray:
    """2D Gaussian KDE on meshgrid (xg, yg) in pure numpy."""
    p = np.asarray(pts, dtype=float)
    n = len(p)
    if n < 5:
        return np.zeros_like(xg)
    hx = max(0.9 * float(np.std(p[:, 0])) * (n ** (-1.0 / 6.0)), 0.08)
    hy = max(0.9 * float(np.std(p[:, 1])) * (n ** (-1.0 / 6.0)), 0.08)
    dx = (xg[..., None] - p[:, 0]) / hx
    dy = (yg[..., None] - p[:, 1]) / hy
    return np.mean(np.exp(-0.5 * (dx ** 2 + dy ** 2)), axis=-1) / (2.0 * np.pi * hx * hy)


def _draw_tail_residual_inset(
    ax_parent: plt.Axes,
    p_true: np.ndarray,
    plot_data: np.lib.npyio.NpzFile,
    specs: list[tuple[str, str, str]],
    xlim: tuple[float, float] = (-0.52, 0.30),
    bbox: list[float] | None = None,
) -> None:
    """Embed compact horizontal median+IQR log-residual distribution on [1e-6, 1e-4] probes."""
    mask = (p_true >= 1e-6) & (p_true <= 1e-4)
    if int(mask.sum()) < 5:
        return
    lt = np.log10(p_true[mask])
    ax_ins = ax_parent.inset_axes(bbox or [0.56, 0.11, 0.41, 0.34])
    ax_ins.set_zorder(10)
    ax_ins.patch.set_facecolor("white")
    ax_ins.patch.set_alpha(0.97)
    for sp in ("top", "right"):
        ax_ins.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_ins.spines[sp].set_linewidth(0.45)
        ax_ins.spines[sp].set_color(pub_style.BLACK)
    ax_ins.axvline(0.0, color=pub_style.BLACK, ls="--", lw=0.65, zorder=1)
    y_vals = np.arange(len(specs))[::-1]
    rng = np.random.default_rng(11)
    for row_i, (k, lbl, col) in enumerate(specs):
        if k not in plot_data:
            continue
        yy = float(y_vals[row_i])
        err = np.log10(np.clip(plot_data[k][mask], 1e-12, 1.0)) - lt
        q25, q50, q75 = np.percentile(err, [25, 50, 75])
        err_clip = np.clip(err, xlim[0] + 0.01, xlim[1] - 0.01)
        sub = err_clip if len(err_clip) <= 80 else err_clip[rng.choice(len(err_clip), 80, replace=False)]
        jy = yy + rng.uniform(-0.18, 0.18, size=len(sub))
        ax_ins.scatter(sub, jy, s=4.0, color=col, alpha=0.28, linewidths=0.0, zorder=2)
        ax_ins.plot([q25, q75], [yy, yy], color=col, ls="-", lw=2.3, solid_capstyle="round", zorder=4)
        ax_ins.scatter([q50], [yy], s=18, color=col, edgecolors="white", linewidths=0.45, zorder=5)
    ax_ins.set_xlim(*xlim)
    ax_ins.set_ylim(-0.55, len(specs) - 0.45)
    ax_ins.set_yticks(y_vals)
    ax_ins.set_yticklabels([s[1] for s in specs], fontsize=5.0, color=pub_style.BLACK)
    for tick_lbl in ax_ins.get_yticklabels():
        tick_lbl.set_bbox(dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92))
    ax_ins.tick_params(axis="x", labelsize=5.0, length=1.8, width=0.45, pad=1.0, colors=pub_style.BLACK)
    ax_ins.tick_params(axis="y", length=0.0, pad=1.8)
    ax_ins.set_xlabel(
        r"Tail $\Delta\log_{10} P_f$", fontsize=5.2, labelpad=1.0, color=pub_style.BLACK,
        bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.92),
    )
    ax_ins.set_title("Tail Residual IQR", fontsize=5.5, pad=1.8, color=pub_style.BLACK)


def _make_phase_tube_figure(
    plot_data: np.lib.npyio.NpzFile,
    colloc_data: np.lib.npyio.NpzFile | None,
    out_dir: Path,
) -> None:
    """Paper Fig. 6: Hybrid TikZ/PGFPlots 2D Duffing phase-space log-potential, velocity control, and spiral tube."""
    import plot_paper_schematics as pps  # noqa: E402

    tex_dir = out_dir.parent / "tex_preview"
    tex_dir.mkdir(parents=True, exist_ok=True)

    r_canon = 1.20
    theta = np.linspace(0.0, 2.0 * np.pi, 240)
    cx, cy = r_canon * np.cos(theta), r_canon * np.sin(theta)
    pot_cmap = fu.make_potential_cmap()

    xlim = (-1.30, 1.30)
    ylim = (-1.58, 1.54)
    pan_w_in, pan_h_in = 2.60, 3.12
    teal = "#1B4F72"
    teal_deep = "#123650"
    terracotta = "#8C3B2B"
    rose = "#555555"

    def _new_borderless_ax() -> tuple[plt.Figure, plt.Axes]:
        fig_p = plt.figure(figsize=(pan_w_in, pan_h_in), dpi=600)
        fig_p.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
        ax_p = fig_p.add_axes([0.0, 0.0, 1.0, 1.0])
        ax_p.set_axis_off()
        ax_p.set_xlim(*xlim)
        ax_p.set_ylim(*ylim)
        ax_p.set_aspect("equal", adjustable="box")
        return fig_p, ax_p

    def _clip_traj_circle(xs: np.ndarray, ys: np.ndarray, r_lim: float) -> tuple[np.ndarray, np.ndarray]:
        r_pts = np.hypot(xs, ys)
        out_idx = np.where(r_pts > r_lim)[0]
        if len(out_idx) == 0:
            return xs, ys
        k = int(out_idx[0])
        if k == 0:
            s = r_lim / max(float(r_pts[0]), 1e-12)
            return xs[:1] * s, ys[:1] * s
        x0, y0 = float(xs[k - 1]), float(ys[k - 1])
        x1, y1 = float(xs[k]), float(ys[k])
        dx, dy = x1 - x0, y1 - y0
        a = dx * dx + dy * dy
        b = 2.0 * (x0 * dx + y0 * dy)
        c = x0 * x0 + y0 * y0 - r_lim * r_lim
        disc = max(b * b - 4.0 * a * c, 0.0)
        t_hit = float(np.clip((-b + np.sqrt(disc)) / max(2.0 * a, 1e-12), 0.0, 1.0))
        return np.append(xs[:k], x0 + t_hit * dx), np.append(ys[:k], y0 + t_hit * dy)

    # Panel (a) rasterized interior + colorbar strip
    fig_a, ax_a = _new_borderless_ax()
    _shade_exterior_circle(ax_a, r_canon)
    if "phase_x1_grid" in plot_data:
        x1g = plot_data["phase_x1_grid"]
        x2g = plot_data["phase_x2_grid"]
        vpred = np.clip(plot_data["phase_v_pred"], 0.0, 1.5)
        vex = np.clip(plot_data["phase_v_exact"], 0.0, 1.5)
        ax_a.contourf(
            x1g, x2g, vpred, levels=np.linspace(0.0, 0.64, 17),
            cmap=pot_cmap, alpha=0.92, extend="max", zorder=2,
        )
        ax_a.contour(
            x1g, x2g, vex, levels=[0.15, 0.30, 0.45],
            colors=fu.BLACK, linestyles=":", linewidths=0.80, alpha=0.75, zorder=3,
        )
        rg = np.hypot(x1g, x2g)
        thg = np.arctan2(x2g, x1g)
        r_vec = rg[:, 0]
        th_vec = np.unwrap(thg[0, :])
        dv_dr, dv_dth = np.gradient(vpred, r_vec, th_vec)
        dv_dx2 = np.sin(thg) * dv_dr + (np.cos(thg) / np.maximum(rg, 0.12)) * dv_dth
        ring_idx = [28, 56]
        ang_idx = np.linspace(4, len(th_vec) - 8, 10, dtype=int)
        qx = x1g[np.ix_(ring_idx, ang_idx)]
        qy = x2g[np.ix_(ring_idx, ang_idx)]
        qv = -dv_dx2[np.ix_(ring_idx, ang_idx)]
        qu = np.zeros_like(qv)
        ax_a.quiver(
            qx, qy, qu, qv, color="#FFFFFF", alpha=0.96, scale=9.0,
            width=0.0092, headwidth=3.5, headlength=3.9, pivot="middle", zorder=5,
        )
        ax_a.quiver(
            qx, qy, qu, qv, color=fu.BLACK, alpha=0.98, scale=9.0,
            width=0.0052, headwidth=3.0, headlength=3.4, pivot="middle", zorder=6,
        )
    if "phase_traj_hist" in plot_data:
        trajs = plot_data["phase_traj_hist"]
        for p_idx in range(min(5, trajs.shape[1])):
            tx, ty = _clip_traj_circle(trajs[:, p_idx, 0], trajs[:, p_idx, 1], r_canon)
            fu.plot_halo_curve(
                ax_a, tx, ty, color=terracotta, ls="-", lw=1.20,
                zorder=4, halo=(p_idx < 3), halo_extra=0.88, alpha=0.92,
            )
    ax_a.plot(cx, cy, color=fu.BLACK, lw=1.25, ls="--", zorder=7)
    ax_a.scatter([0.0], [0.0], color=fu.BLACK, s=30, edgecolors="white", linewidths=0.65, zorder=8)
    fig_a.savefig(tex_dir / "fig_m2_pa.png", dpi=600)
    plt.close(fig_a)

    fig_cb = plt.figure(figsize=(0.24, 3.00), dpi=600)
    fig_cb.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax_cb = fig_cb.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_cb.set_axis_off()
    cb_grad = np.linspace(0.0, 0.64, 256)[:, None] * np.ones((1, 8))
    ax_cb.imshow(cb_grad, origin="lower", aspect="auto", cmap=pot_cmap, vmin=0.0, vmax=0.64, alpha=0.92)
    fig_cb.savefig(tex_dir / "fig_m2_cb.png", dpi=600)
    plt.close(fig_cb)

    # Panel (b) rasterized interior: Baseline collocation
    fig_b, ax_b = _new_borderless_ax()
    _shade_exterior_circle(ax_b, r_canon)
    rng = np.random.default_rng(7)
    med_donis = 0.82
    if colloc_data is not None and "donis_x1" in colloc_data:
        r_d = np.clip(colloc_data["donis_xi"][:, 3], 0.5, 2.0)
        dx1 = colloc_data["donis_x1"] / r_d * r_canon
        dx2 = colloc_data["donis_x2"] / r_d * r_canon
        med_donis = float(np.median(np.hypot(dx1, dx2) / r_canon))
        n_d = min(750, len(r_d))
        idx_d = rng.choice(len(r_d), size=n_d, replace=False)
        ax_b.scatter(
            dx1[idx_d], dx2[idx_d], s=7.2, color=terracotta, marker="o", alpha=0.40, linewidths=0.0, zorder=2,
        )
        r_med = med_donis * r_canon
        ax_b.plot(r_med * np.cos(theta), r_med * np.sin(theta), color=terracotta, ls="-.", lw=1.10, alpha=0.88, zorder=5)
    if colloc_data is not None and "fipinns_x1" in colloc_data:
        r_f = np.clip(colloc_data["fipinns_xi"][:, 3], 0.5, 2.0)
        n_f = min(750, len(r_f))
        idx_f = rng.choice(len(r_f), size=n_f, replace=False)
        ax_b.scatter(
            colloc_data["fipinns_x1"][idx_f] / r_f[idx_f] * r_canon,
            colloc_data["fipinns_x2"][idx_f] / r_f[idx_f] * r_canon,
            s=8.4, color=rose, marker="^", alpha=0.42, linewidths=0.0, zorder=3,
        )
    ax_b.plot(cx, cy, color=fu.BLACK, lw=1.25, ls="--", zorder=6)
    ax_b.scatter([0.0], [0.0], color=fu.BLACK, s=30, edgecolors="white", linewidths=0.65, zorder=7)
    fig_b.savefig(tex_dir / "fig_m2_pb.png", dpi=600)
    plt.close(fig_b)

    # Panel (c) rasterized interior: Phase-2 spiral tube & 2D density
    fig_c, ax_c = _new_borderless_ax()
    _shade_exterior_circle(ax_c, r_canon)
    med_ld = 0.46
    if "phase_tube_cloud" in plot_data:
        tc = plot_data["phase_tube_cloud"]
        med_ld = float(np.median(np.hypot(tc[:, 0], tc[:, 1]) / r_canon))
        n_c = min(1600, len(tc))
        idx_c = rng.choice(len(tc), size=n_c, replace=False)
        ax_c.scatter(
            tc[idx_c, 0], tc[idx_c, 1], s=7.2, color=teal, alpha=0.36, linewidths=0.0, zorder=2,
        )
        gx, gy = np.meshgrid(np.linspace(-1.22, 1.22, 70), np.linspace(-1.22, 1.22, 70))
        kde_sub = tc[rng.choice(len(tc), size=min(2500, len(tc)), replace=False)]
        zz = fu.kde_2d(kde_sub, gx, gy, min_hx=0.08, min_hy=0.08)
        zz = np.where(np.hypot(gx, gy) <= r_canon, zz, 0.0)
        z_max = float(np.max(zz))
        if z_max > 0:
            ax_c.contourf(
                gx, gy, zz, levels=[0.20 * z_max, 0.46 * z_max, 0.72 * z_max, z_max * 1.1],
                colors=["#DCE7EE", "#95B3C6", teal], alpha=0.24, zorder=3,
            )
            ax_c.contour(
                gx, gy, zz, levels=[0.28 * z_max, 0.56 * z_max],
                colors=teal_deep, linewidths=1.05, alpha=0.95, zorder=4,
            )
        r_med_ld = med_ld * r_canon
        ax_c.plot(
            r_med_ld * np.cos(theta), r_med_ld * np.sin(theta),
            color=teal_deep, ls="-.", lw=1.05, alpha=0.85, zorder=4.5,
        )
    if "phase_traj_hist" in plot_data:
        trajs = plot_data["phase_traj_hist"]
        for p_idx in range(min(4, trajs.shape[1])):
            tx, ty = _clip_traj_circle(trajs[:, p_idx, 0], trajs[:, p_idx, 1], r_canon)
            fu.plot_halo_curve(
                ax_c, tx, ty, color=fu.BLACK, ls="-", lw=1.05,
                zorder=5, halo=(p_idx == 0), halo_extra=0.95, alpha=0.84,
            )
    ax_c.plot(cx, cy, color=fu.BLACK, lw=1.25, ls="--", zorder=6)
    ax_c.scatter([0.0], [0.0], color=fu.BLACK, s=30, edgecolors="white", linewidths=0.65, zorder=7)
    fig_c.savefig(tex_dir / "fig_m2_pc.png", dpi=600)
    plt.close(fig_c)

    body = r"""
\definecolor{mrose}{HTML}{555555}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,6.62cm);

\node[head] at (0.20cm,6.24cm) {(a) Potential \& $-\partial_{x_2}\hat{V}_\Phi e_2$ control};
\node[head] at (7.18cm,6.24cm) {(b) Baseline collocation};
\node[head] at (11.96cm,6.24cm) {(c) Phase-2 spiral tube \& density};

% Panel (a): Polar potential contour + quiver
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(1.32cm,1.10cm)},width=3.80cm,height=4.56cm,
  xmin=-1.30,xmax=1.30,ymin=-1.58,ymax=1.54,
  xtick={-1,0,1},
  ytick={-1,-0.5,0,0.5,1,1.5},
  yticklabels={$-1.0$,$-0.5$,$0.0$,$0.5$,$1.0$,$1.5$},
  xlabel={Displacement $x_1$},
  ylabel={Velocity $x_2$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
  ylabel style={at={(axis description cs:-0.21,0.5)},anchor=south},
]
\addplot[forget plot] graphics [xmin=-1.30,xmax=1.30,ymin=-1.58,ymax=1.54] {fig_m2_pa.png};
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{6.3}{7.3}\selectfont\bfseries]
  at (axis cs:0.98,1.24) {$\partial D$};
\end{axis}

% Colorbar for Panel (a)
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  axis y line*=right,axis x line=none,
  at={(5.24cm,1.10cm)},width=0.20cm,height=4.56cm,
  xmin=0,xmax=1,ymin=0,ymax=0.64,
  ytick={0.0,0.2,0.4,0.6},
  yticklabels={0.0,0.2,0.4,0.6},
  yticklabel style={font=\fontsize{6.4}{7.6}\selectfont},
]
\addplot[forget plot] graphics [xmin=0,xmax=1,ymin=0,ymax=0.64] {fig_m2_cb.png};
\draw[black,line width=0.48pt] (axis cs:0,0) rectangle (axis cs:1,0.64);
\end{axis}
\node[rotate=90,anchor=center,font=\fontsize{7.2}{8.4}\selectfont] at (6.24cm,3.38cm) {$\hat{V}_\Phi(x_1, x_2, T)$};

% Panel (b): Baseline collocation
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(7.18cm,1.10cm)},width=3.80cm,height=4.56cm,
  xmin=-1.30,xmax=1.30,ymin=-1.58,ymax=1.54,
  xtick={-1,0,1},
  ytick={-1,-0.5,0,0.5,1,1.5},
  yticklabels=\empty,
  xlabel={Displacement $x_1$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
  legend style={
    at={(0.50,0.985)},anchor=north,
    draw=none,fill=none,inner sep=0pt,column sep=5pt,
    nodes={font=\fontsize{6.1}{7.1}\selectfont},
  },
  legend columns=2,
]
\addplot[forget plot] graphics [xmin=-1.30,xmax=1.30,ymin=-1.58,ymax=1.54] {fig_m2_pb.png};
\addlegendimage{only marks,mark=*,mark size=1.65pt,color=morange,mark options={draw=morange,fill=morange}}
\addlegendentry{DONIS ($L_2$)}
\addlegendimage{only marks,mark=triangle*,mark size=1.85pt,color=mrose,mark options={draw=mrose,fill=mrose}}
\addlegendentry{FI-PINNs ($\Omega_F$)}
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries]
  at (axis cs:0.0,-1.40) {Med.\ $r/R = @MED_DONIS@$};
\end{axis}

% Panel (c): Phase-2 spiral tube & density
\begin{axis}[
  mresult,
  ymajorgrids=false,xmajorgrids=false,
  at={(11.96cm,1.10cm)},width=3.80cm,height=4.56cm,
  xmin=-1.30,xmax=1.30,ymin=-1.58,ymax=1.54,
  xtick={-1,0,1},
  ytick={-1,-0.5,0,0.5,1,1.5},
  yticklabels=\empty,
  xlabel={Displacement $x_1$},
  xlabel style={at={(axis description cs:0.5,-0.14)},anchor=north},
  legend style={
    at={(0.50,0.985)},anchor=north,
    draw=none,fill=none,inner sep=0pt,
    nodes={font=\fontsize{6.2}{7.2}\selectfont},
  },
]
\addplot[forget plot] graphics [xmin=-1.30,xmax=1.30,ymin=-1.58,ymax=1.54] {fig_m2_pc.png};
\addlegendimage{only marks,mark=*,mark size=1.65pt,color=mteal,mark options={draw=mteal,fill=mteal}}
\addlegendentry{LD Tube $\tilde{\mathbb{P}}$}
\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries]
  at (axis cs:0.0,-1.40) {Med.\ $r/R = @MED_LD@$ (core)};
\end{axis}

\end{tikzpicture}
\end{document}
"""
    tex_src = pps._tikz_preamble(6.62) + (
        body.replace("@MED_DONIS@", f"{med_donis:.2f}").replace("@MED_LD@", f"{med_ld:.2f}")
    )
    pps._compile_tikz_figure(tex_src, "fig_m2_phase_tube", out_dir.parent, out_dir)



def _make_tail_accuracy_figure_2d(plot_data: np.lib.npyio.NpzFile, metrics: dict, out_dir: Path) -> None:
    """Figure C.4 (Fig. 15): Native TikZ/PGFPlots Log-parity and stratified LRE on 2D Duffing."""
    series_specs = [
        ("pred_vanilla_bke", "vanilla_bke", "Vanilla BKE"),
        ("pred_deepokan_hjb", "deepokan_hjb", "Cheby-DeepOKAN-HJB (HBC, FP)"),
        ("pred_piratenet_bke", "piratenet_bke", "PirateNet-BKE"),
        ("pred_piratenet_hjb_hardbc", "piratenet_hjb_hardbc", "PirateNet-HJB (HBC, FP)"),
        ("pred_score_logpde_hardbc", "score_logpde_hardbc", "Log-PDE (HBC, FP)"),
        ("pred_fipinns_bke", "fipinns_bke", "FI-PINNs"),
        ("pred_donis_bke", "donis_bke", "DONIS"),
        ("pred_mv_deeponet", "mv_deeponet", "MV-DeepONet"),
        ("pred_ce_hjb", "ce_hjb", "CE-HJB"),
        ("pred_score_logpde", "score_logpde", "Unscaled Log-PDE"),
        ("pred_hjb_donis", "hjb_donis", "Log-HJB+DONIS"),
        ("pred_ld_warmup", "ld_warmup", "LD-Warmup"),
        ("pred_ld_full", "ld_full", "LD-Full (Ours)"),
    ]
    inset_specs = [
        ("pred_ld_full", "LD-Full"),
        ("pred_piratenet_hjb_hardbc", "Pirate-HBC"),
        ("pred_score_logpde_hardbc", "Log-PDE-HBC"),
        ("pred_deepokan_hjb", "Cheby-HBC"),
    ]
    fu.render_tail_accuracy_tikz(
        stem="fig_m2_tail_accuracy",
        bench_tag="2D Duffing",
        plot_data=plot_data,
        metrics=metrics,
        out_dir=out_dir,
        series_specs=series_specs,
        inset_specs=inset_specs,
        inset_xlim=(-0.48, 0.30),
        parity_xlabel=r"Polar PDE Reference $\log_{10} P_f^{\mathrm{true}}$",
        lre_xlabel="Failure probability regime (2D Duffing)",
        parity_ylim=(-7.35, 0.45),
        parity_yticks=(-6, -4, -2, 0),
        lre_ylim=(0.016, 15.0),
        lre_yticks=(0.02, 0.1, 1.0, 10.0),
        lre_yticklabels=(r"$2{\times}10^{-2}$", r"$10^{-1}$", r"$10^{0}$", r"$10^{1}$"),
        tail_callout_y=-2.35,
        zero_floor_callout=False,
        ratio_style="bracket",
        exclude_warmup_from_best=True,
        inset_seed=11,
        height_cm=7.78,
    )


def _make_fpft_and_is_figure_2d(plot_data: np.lib.npyio.NpzFile, metrics: dict, out_dir: Path) -> None:
    """Fig. 16: Native TikZ/PGFPlots 2D Oscillatory FPFT PDF recovery & Certified 2D Girsanov IS convergence."""
    import plot_paper_schematics as pps  # noqa: E402

    def _fmt_coords(
        xs: list[float] | np.ndarray,
        ys: list[float] | np.ndarray,
        xfmt: str = "{:.4f}",
        yfmt: str = "{:.4f}",
        y_cap: float | None = None,
    ) -> str:
        pts = []
        for x, y in zip(xs, ys):
            xv = int(x) if "d" in xfmt else float(x)
            yv = float(y)
            if y_cap is not None:
                yv = min(yv, y_cap)
            yv_out = int(yv) if "d" in yfmt else yv
            pts.append(f"({xfmt.format(xv)},{yfmt.format(yv_out)})")
        return " ".join(pts)

    t = plot_data["fpft_t"]

    def _norm_pdf(y: np.ndarray) -> np.ndarray:
        y_pos = np.maximum(y, 0.0)
        m = float(np.trapezoid(y_pos, t))
        return y_pos / m if m > 1e-12 else y_pos

    ref_pdf = _norm_pdf(plot_data["fpft_pdf_true"])
    van_pdf = _norm_pdf(plot_data["fpft_pdf_vanilla_bke"])
    fi_pdf = _norm_pdf(plot_data["fpft_pdf_fipinns_bke"]) if "fpft_pdf_fipinns_bke" in plot_data else np.zeros_like(t)
    don_pdf = _norm_pdf(plot_data["fpft_pdf_donis_bke"])
    pir_pdf = _norm_pdf(plot_data["fpft_pdf_piratenet_hjb_hardbc"]) if "fpft_pdf_piratenet_hjb_hardbc" in plot_data else np.zeros_like(t)
    ld_pdf = _norm_pdf(plot_data["fpft_pdf_ld_full"])

    idx_sub = np.arange(0, len(t), 2)
    if idx_sub[-1] != len(t) - 1:
        idx_sub = np.append(idx_sub, len(t) - 1)
    t_sub = t[idx_sub]

    ref_fill = (
        f"({float(t[0]):.4f},0.0000) "
        + _fmt_coords(t, ref_pdf, "{:.4f}", "{:.4f}", y_cap=1.40)
        + f" ({float(t[-1]):.4f},0.0000)"
    )
    w1_m2 = float(metrics["evaluation"]["tail_summary"]["ld_full"]["fpft_w1_mean"])
    ks_m2 = float(metrics["evaluation"]["tail_summary"]["ld_full"]["fpft_ks_mean"])

    scale_pf = 1e5
    rm = plot_data["conv_running_mean"] * scale_pf
    rse = plot_data["conv_running_se"] * scale_pf
    ns = np.arange(1, len(rm) + 1)
    p_true_raw = float(plot_data["conv_pf_pde"][0])
    p_true = p_true_raw * scale_pf
    p_sus = float(plot_data["conv_pf_sus"][0]) * scale_pf
    se_sus = float(plot_data["conv_se_sus"][0]) * scale_pf
    case1 = metrics["evaluation"]["rare_is_cases"][1]
    sus_rollouts = int(case1["sus_rollouts"])
    se_ratio = float(plot_data["b2_se_ratio500"][0]) if "b2_se_ratio500" in plot_data else float(case1["se_sus"] / max(case1["se_is"], 1e-15))
    vrf_e5 = float(plot_data["b2_vrf500"][0]) / 1e5 if "b2_vrf500" in plot_data else float(case1["vrf"]) / 1e5
    ess_pct = float(plot_data["b2_ess500"][0]) if "b2_ess500" in plot_data else float(case1["ess_pct"])
    m_raw, e_raw = f"{p_true_raw:.2e}".split("e")
    p_true_sci_tex = rf"${m_raw}\times 10^{{{int(e_raw)}}}$"

    idx_is = np.unique(np.geomspace(20, len(rm), num=90, dtype=int)) - 1
    ns_i = ns[idx_is]
    rm_i = rm[idx_is]
    lo_i = rm_i - rse[idx_is]
    hi_i = rm_i + rse[idx_is]
    poly_is = _fmt_coords(ns_i, hi_i, "{:d}", "{:.4f}") + " " + _fmt_coords(ns_i[::-1], lo_i[::-1], "{:d}", "{:.4f}")

    body = r"""
\definecolor{mrose}{HTML}{555555}
\begin{document}
\begin{tikzpicture}
\useasboundingbox (0,0) rectangle (16.51cm,6.92cm);

\node[head] at (0.25cm,6.54cm) {(a) 2D Duffing FPFT density};
\node[head] at (8.55cm,6.54cm) {(b) Symmetric-Verlet 2D Girsanov IS};

\begin{axis}[
  mresult,
  at={(1.52cm,1.14cm)},width=6.40cm,height=4.80cm,
  xmin=0.10,xmax=5.15,ymin=-0.03,ymax=1.10,
  xtick={1,2,3,4,5},
  ytick={0.0,0.2,0.4,0.6,0.8,1.0},
  xlabel={First-passage time $t$},
  ylabel={Normalized FPFT density $\tilde{f}_{\tau_D}(t)$},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.15,0.5)},anchor=south},
  legend style={
    at={(0.99,0.98)},anchor=north east,
    draw=none,fill=white,fill opacity=0.92,text opacity=1,
    inner sep=1.4pt,column sep=4pt,row sep=0.2pt,cells={anchor=west},
    nodes={font=\fontsize{5.9}{6.8}\selectfont},
    legend image post style={scale=0.65},
  },
  legend columns=2,
]
\addplot[mgrey,dotted,line width=0.95pt,opacity=0.76] coordinates {@VAN_A@};
\addlegendentry{Vanilla BKE}

\addplot[mblue!85,densely dashed,line width=0.98pt,opacity=0.78] coordinates {@PIR_A@};
\addlegendentry{PirateNet-HJB (HBC)}

\addplot[mrose,dashdotted,line width=0.96pt,opacity=0.76] coordinates {@FI_A@};
\addlegendentry{FI-PINNs}

\addplot[white,solid,line width=2.45pt,forget plot] coordinates {@LD_A@};
\addplot[mteal,solid,line width=1.55pt,mark=pentagon*,mark repeat=7,mark size=1.85pt,mark options={solid,fill=white}]
  coordinates {@LD_A@};
\addlegendentry{LD-Full (Ours)}

\addplot[morange,dashed,line width=1.02pt,opacity=0.76] coordinates {@DON_A@};
\addlegendentry{DONIS}

\addplot[black,densely dotted,line width=1.25pt] coordinates {@REF_A@};
\addlegendentry{Polar PDE Ref.}

\coordinate (w1pt) at (axis cs:1.45,0.72);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=left,inner sep=1.4pt,font=\fontsize{6.0}{7.0}\selectfont\bfseries]
  at (w1pt) {$W_1 = @W1_M2@$\\$\mathrm{KS} = @KS_M2@$};

\begin{axis}[
  mresult,
  at={(9.68cm,1.14cm)},width=6.48cm,height=4.80cm,
  xmode=log,log basis x=10,
  xmin=16,xmax=2400,ymin=0.74,ymax=1.27,
  xtick={100,1000},xticklabels={$10^2$,$10^3$},
  ytick={0.8,0.9,1.0,1.1,1.2},
  xlabel={2D Girsanov IS trajectories $N_{\mathrm{IS}}$},
  ylabel={Failure probability $\hat{P}_f$ ($\times 10^{-5}$)},
  xlabel style={at={(axis description cs:0.5,-0.135)},anchor=north},
  ylabel style={at={(axis description cs:-0.155,0.5)},anchor=south},
  legend style={
    at={(0.46,0.03)},anchor=south,
    draw=none,
    fill=white,fill opacity=0.88,text opacity=1,
    inner sep=1.6pt,row sep=0.3pt,cells={anchor=west},
    nodes={font=\fontsize{5.9}{6.8}\selectfont},
    legend image post style={scale=0.65},
  },
]
\addplot[draw=none,fill=black!3,forget plot] coordinates {
  (16,@SUS_LO@) (2400,@SUS_LO@) (2400,@SUS_HI@) (16,@SUS_HI@)
};
\addplot[black!45,dashed,line width=0.55pt,forget plot] coordinates {(16,@SUS_LO@) (2400,@SUS_LO@)};
\addplot[black!45,dashed,line width=0.55pt,forget plot] coordinates {(16,@SUS_HI@) (2400,@SUS_HI@)};
\addlegendimage{area legend,draw=black!45,line width=0.55pt,fill=black!3}
\addlegendentry{SuS ($N=@SUS_N@$)}

\addplot[black,solid,line width=1.15pt] coordinates {(16,@P_TRUE@) (2400,@P_TRUE@)};
\addlegendentry{Polar PDE (@P_TRUE_SCI@)}

\addplot[draw=none,fill=mteal!10,forget plot] coordinates {@POLY_IS@};
\addplot[white,solid,line width=2.40pt,forget plot] coordinates {@MEAN_IS@};
\addplot[mteal,solid,line width=1.45pt] coordinates {@MEAN_IS@};
\addlegendentry{LD-IS $\pm 1\,\mathrm{SE}$}

\draw[black,dotted,line width=0.78pt] (axis cs:500,0.74) -- (axis cs:500,1.27);
\addplot[only marks,mark=*,mark size=1.85pt,mark options={fill=mteal,draw=white,line width=0.65pt},forget plot] coordinates {(500,@Y_AT_500@)};

\draw[black,line width=0.52pt] (axis cs:1740,@BRK_LO@) -- (axis cs:2180,@BRK_LO@);
\draw[black,line width=0.52pt] (axis cs:1740,@BRK_HI@) -- (axis cs:2180,@BRK_HI@);
\draw[<->,>=Latex,black,line width=0.65pt]
  (axis cs:1960,@BRK_LO@) -- (axis cs:1960,@BRK_HI@);
\coordinate (se2pt) at (axis cs:1720,0.965);
\end{axis}

\node[draw=none,fill=white,fill opacity=0.96,text opacity=1,
      align=center,inner sep=1.6pt,font=\fontsize{5.9}{6.9}\selectfont,anchor=east]
  at (se2pt) {\textbf{@SE_RATIO@$\times$ tighter SE}};

\node[draw=none,fill=white,fill opacity=0.88,text opacity=1,
      align=center,inner sep=1.4pt,font=\fontsize{5.8}{6.8}\selectfont,anchor=center]
  at (11.63cm,5.57cm) {Mode B IS ($N_{\mathrm{IS}}=500$)\\\textbf{@VRF_E5@$\times 10^5$ VRF} $\cdot$ \textbf{@ESS_PCT@\% ESS}};

\end{tikzpicture}
\end{document}
"""
    repls = {
        "@REF_FILL_A@": ref_fill,
        "@VAN_A@": _fmt_coords(t_sub, van_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=1.40),
        "@PIR_A@": _fmt_coords(t_sub, pir_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=1.40),
        "@FI_A@": _fmt_coords(t_sub, fi_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=1.40),
        "@LD_A@": _fmt_coords(t_sub, ld_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=1.40),
        "@DON_A@": _fmt_coords(t_sub, don_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=1.40),
        "@REF_A@": _fmt_coords(t_sub, ref_pdf[idx_sub], "{:.4f}", "{:.4f}", y_cap=1.40),
        "@W1_M2@": f"{w1_m2:.3f}",
        "@KS_M2@": f"{ks_m2:.3f}",
        "@SUS_LO@": f"{p_sus - se_sus:.4f}",
        "@SUS_HI@": f"{p_sus + se_sus:.4f}",
        "@SUS_N@": f"{sus_rollouts:,}".replace(",", "{,}"),
        "@P_TRUE@": f"{p_true:.4f}",
        "@P_TRUE_SCI@": p_true_sci_tex,
        "@POLY_IS@": poly_is,
        "@MEAN_IS@": _fmt_coords(ns_i, rm_i, "{:d}", "{:.4f}"),
        "@Y_AT_500@": f"{float(np.interp(500.0, ns_i, rm_i)):.4f}",
        "@BRK_LO@": f"{p_sus - se_sus * 0.96:.4f}",
        "@BRK_HI@": f"{p_sus + se_sus * 0.96:.4f}",
        "@SE_RATIO@": f"{se_ratio:.1f}",
        "@VRF_E5@": f"{vrf_e5:.2f}",
        "@ESS_PCT@": f"{ess_pct:.1f}",
    }
    for k, v in repls.items():
        body = body.replace(k, v)

    tex_src = pps._tikz_preamble(height_cm=6.92) + body
    pps._compile_tikz_figure(tex_src, "fig_m2_fpft_and_is", out_dir.parent, out_dir)


def _write_latex_table_2d(csv_path: Path, metrics: dict, out_tex: Path) -> None:
    """Generate clean booktabs LaTeX comparison table from real Milestone 2 CSV."""
    with csv_path.open("r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    paradigm_order = [
        "MV-DeepONet",
        "Vanilla PI-DeepONet",
        "RBA-ModMLP BKE",
        "PirateNet-BKE",
        "FI-PINNs-DeepONet",
        "DONIS",
        "CE-HJB",
        "Log-HJB + DONIS",
        "PirateNet-HJB",
        "Score-LogPDE",
        "DeepOKAN-HJB (Hard-BC)",
        "PirateNet-HJB (Hard-BC)",
        "Score-LogPDE (Hard-BC)",
        "LD-PI-DeepONet (1-Head)",
        "LD-PI-DeepONet (Warm-up)",
        "LD-PI-DeepONet (Full)",
    ]
    rank_map = {m: idx for idx, m in enumerate(paradigm_order)}
    rows = sorted(raw_rows, key=lambda r: rank_map.get(r["method"], 999))

    def fmt_col(vals: list[float], idx: int, fmt: str, lower_better: bool = True) -> str:
        order = np.argsort(vals if lower_better else [-v for v in vals])
        s = fmt.format(vals[idx]).replace(",", "{,}")
        if idx == order[0]:
            return f"\\textbf{{{s}}}"
        if idx == order[1]:
            return f"\\underline{{{s}}}"
        return f"${s}$" if vals[idx] < 0 else s

    lre_tail = [float(r["lre_1e6_1e4"]) for r in rows]
    mre_tail = [float(r["mre_1e6_1e4_pct"]) for r in rows]
    lre_mid = [float(r["lre_1e4_1e2"]) for r in rows]
    r2s = [float(r["r2_log"]) for r in rows]
    w1s = [float(r["fpft_w1"]) for r in rows]
    kss = [float(r["fpft_ks"]) for r in rows]
    lats = [float(r["latency_ms"]) for r in rows]

    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \footnotesize",
        r"  \setlength{\tabcolsep}{4.2pt}",
        (
            r"  \caption{\textbf{Milestone 2 benchmark on 2D hypoelliptic Duffing--Van der Pol oscillator ($\varepsilon \in [0.035, 0.12]$).}"
            r" Evaluated across 36 unseen 4D system configurations against exact staggered-polar Crank--Nicolson PDE reference."
            r" Best neural surrogate in \textbf{bold}, second best \underline{underlined}."
            r" \emph{Notice that} velocity-channel Doob--Girsanov tube sampling stabilizes rare-event spiral escape without diffusion in position $x_1$.}"
        ),
        r"  \label{tab:milestone2_results}",
        r"  \begin{tabular}{lccccccc}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{Tail $[10^{-6}, 10^{-4}]$} & Mid $[10^{-4}, 10^{-2}]$ & Global & \multicolumn{2}{c}{FPFT PDF} & Cost \\",
        r"    \cmidrule(lr){2-3} \cmidrule(lr){4-4} \cmidrule(lr){5-5} \cmidrule(lr){6-7} \cmidrule(lr){8-8}",
        r"    Method & $\mathrm{LRE}$ $\downarrow$ & $\mathrm{MRE}$ (\%) $\downarrow$ & $\mathrm{LRE}$ $\downarrow$ & $R^2_{\log}$ $\uparrow$ & $W_1$ $\downarrow$ & $\mathrm{KS}$ $\downarrow$ & ms/q $\downarrow$ \\",
        r"    \midrule",
    ]
    display_map = {
        "Vanilla PI-DeepONet": "Vanilla BKE PI-DeepONet",
        "Log-HJB + DONIS": "Log-HJB+DONIS",
        "LD-PI-DeepONet (Full)": r"\textbf{LD-PI-DeepONet (Full)}",
    }
    for i, r in enumerate(rows):
        if r["method"] == "LD-PI-DeepONet (1-Head)":
            lines.append(r"    \cmidrule(lr){1-8}")
        name = display_map.get(r["method"], r["method"])
        c1 = fmt_col(lre_tail, i, "{:.3f}", True)
        c2 = fmt_col(mre_tail, i, "{:,.1f}", True)
        c3 = fmt_col(lre_mid, i, "{:.3f}", True)
        c4 = fmt_col(r2s, i, "{:.3f}", False)
        c5 = fmt_col(w1s, i, "{:.3f}", True)
        c6 = fmt_col(kss, i, "{:.3f}", True)
        c7 = fmt_col(lats, i, "{:.3f}", True)
        prefix = r"    \rowcolor{oursbg}" if r["method"] == "LD-PI-DeepONet (Full)" else "    "
        lines.append(f"{prefix}{name} & {c1} & {c2} & {c3} & {c4} & {c5} & {c6} & {c7} \\\\")

    vrf_med_str = f"{metrics['evaluation']['vrf_median']:,.0f}".replace(",", "{,}")
    ess_mean = metrics["evaluation"]["ess_mean_pct"]
    lines.extend([
        r"    \midrule",
        f"    \\multicolumn{{8}}{{l}}{{\\footnotesize Certified 2D Girsanov IS ($N_{{\\mathrm{{IS}}}}=500$): median $\\mathrm{{VRF}} = {vrf_med_str}\\times$, mean $\\mathrm{{ESS}} = {ess_mean:.1f}\\%$.}} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    results_dir = Path("results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with (results_dir / "milestone2_metrics.json").open("r", encoding="utf-8") as f:
        metrics = json.load(f)
    plot_data_raw = np.load(results_dir / "milestone2_plot_data.npz")
    plot_data = {k: plot_data_raw[k] for k in plot_data_raw.files}
    fp_preds_p = results_dir / "rev_fp_plot_preds.npz"
    if fp_preds_p.exists():
        fpp = np.load(fp_preds_p, allow_pickle=False)
        for src_k, dst_k in [
            ("b2_score_logpde_hardbc_FP", "pred_score_logpde_hardbc"),
            ("b2_piratenet_hjb_hardbc_FP", "pred_piratenet_hjb_hardbc"),
            ("b2_cheby_deepokan_hjb_FP", "pred_deepokan_hjb"),
        ]:
            if src_k in fpp and dst_k in plot_data:
                plot_data[dst_k] = fpp[src_k]
    m2_ref_p = results_dir / "rev_m2_ref_cache.npz"
    if m2_ref_p.exists():
        m2r = np.load(m2_ref_p, allow_pickle=False)
        if "q_pf_true" in m2r and "pf_true" in plot_data:
            plot_data["pf_true"] = m2r["q_pf_true"]
        elif "pf_true" in m2r and "pf_true" in plot_data:
            plot_data["pf_true"] = m2r["pf_true"]
    tr_p = results_dir / "rev_conv_traces_b1b2.npz"
    if tr_p.exists():
        trd = np.load(tr_p, allow_pickle=False)
        p_ref_208 = 1.15119e-5
        se500 = float(trd["b2_rse"][499])
        vrf500_208 = p_ref_208 * (1.0 - p_ref_208) / (500.0 * se500 * se500)
        plot_data["conv_running_mean"] = trd["b2_rm"]
        plot_data["conv_running_se"] = trd["b2_rse"]
        plot_data["conv_pf_pde"] = np.array([p_ref_208])
        plot_data["b2_vrf500"] = np.array([vrf500_208])
        plot_data["b2_ess500"] = trd["b2_ess500"]
        plot_data["b2_se_ratio500"] = trd["b2_se_ratio500"]
    colloc_path = results_dir / "collocation_samples_m2.npz"
    colloc_data = np.load(colloc_path) if colloc_path.exists() else None

    _make_phase_tube_figure(plot_data, colloc_data, fig_dir)
    _make_tail_accuracy_figure_2d(plot_data, metrics, fig_dir)
    _make_fpft_and_is_figure_2d(plot_data, metrics, fig_dir)
    _write_latex_table_2d(results_dir / "milestone2_table.csv", metrics, results_dir / "milestone2_table.tex")
    print("Generated 3 Milestone 2 figures and milestone2_table.tex in results/.")


if __name__ == "__main__":
    main()
