"""Generate one positioning figure and two deep mechanism figures for the paper."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import fig_utils as fu  # noqa: E402
import plot_fig1_overview as p1  # noqa: E402
import pub_style  # noqa: E402

C_INK = p1.C_INK
C_EDGE = p1.C_EDGE
C_SLATE = p1.C_SLATE
C_HAIR = p1.C_HAIR
C_BG_SUBTLE = p1.C_BG_SUBTLE
C_BLUE = p1.C_BLUE
C_TEAL = p1.C_TEAL
C_ORANGE = p1.C_ORANGE


def _new_canvas(aspect: float) -> tuple[Any, Any, float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Create a normalized 6.50 in exact-width schematic canvas with matching aspect height."""
    fig, _ = fu.make_gap3_figure(aspect=aspect, style_fn=pub_style.apply_pub_style)
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.patch.set_visible(False)
    h_coord = 100.0 * aspect
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, h_coord)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax, h_coord, [], []


def _draw_status_glyph(ax: Any, cx: float, cy: float, status: str, radius: float = 1.08, zorder: int = 6) -> None:
    """Draw a vector status circle: 'full' (teal dot), 'partial' (orange half), or 'none' (open ring)."""
    if status == "full":
        ax.add_patch(mpatches.Circle((cx, cy), radius=radius * 1.24, fc="#D1FAE5", ec="none", alpha=0.80, zorder=zorder - 0.3))
        ax.add_patch(mpatches.Circle((cx, cy), radius=radius, fc=C_TEAL, ec="#FFFFFF", lw=0.55, zorder=zorder))
        ax.add_patch(mpatches.Circle((cx - radius * 0.25, cy + radius * 0.25), radius=radius * 0.22, fc="#FFFFFF", ec="none", alpha=0.75, zorder=zorder + 0.3))
    elif status == "partial":
        ax.add_patch(mpatches.Circle((cx, cy), radius=radius, fc="#FFF7ED", ec=C_ORANGE, lw=0.68, zorder=zorder))
        wedge = mpatches.Wedge((cx, cy), radius, 90.0, 270.0, facecolor=C_ORANGE, edgecolor="none", zorder=zorder + 0.2)
        ax.add_patch(wedge)
        ax.plot([cx, cx], [cy - radius + 0.05, cy + radius - 0.05], color=C_ORANGE, lw=0.45, ls="-", zorder=zorder + 0.3)
    else:
        ax.add_patch(mpatches.Circle((cx, cy), radius=radius * 0.94, fc="#FFFFFF", ec="#94A3B8", lw=0.68, zorder=zorder))


def _log_norm_cdf_vec(z: np.ndarray) -> np.ndarray:
    """Numerically exact log standard-normal CDF across extreme negative tails without underflow."""
    out = np.empty_like(z, dtype=float)
    pos = z > -5.0
    if np.any(pos):
        cdf_pos = 0.5 * (1.0 + np.vectorize(math.erf)(z[pos] / math.sqrt(2.0)))
        out[pos] = np.log(np.maximum(cdf_pos, 1e-300))
    if np.any(~pos):
        zt = z[~pos]
        out[~pos] = -0.5 * zt ** 2 - np.log(-zt * math.sqrt(2.0 * math.pi)) - np.log1p(1.0 / (zt ** 2))
    return out


# ---------------------------------------------------------------------------
# Figure 1: Topographic Phase Landscape & Isometric 3D Manifold Lift
# ---------------------------------------------------------------------------
def _iso_proj(
    u: np.ndarray | float,
    v: np.ndarray | float,
    z: np.ndarray | float,
    x0: float,
    y0: float,
    sx: float,
    sy: float,
    sz: float,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Orthographic isometric projection viewing from front-right absorbing rim toward basin."""
    px = x0 + sx * (u + 0.52 * v)
    py = y0 + sy * (-0.34 * u + 0.38 * v) + sz * z
    return px, py


def _draw_iso_surface(
    ax: Any,
    U: np.ndarray,
    V: np.ndarray,
    Z: np.ndarray,
    x0: float,
    y0: float,
    sx: float,
    sy: float,
    sz: float,
    cmap: Any,
    vmin: float,
    vmax: float,
    ec: str,
    lw: float,
    alpha: float,
    zorder: int,
    wire_alpha: float = 0.55,
    shade_strength: float = 0.0,
    spec_strength: float = 0.0,
) -> None:
    """Render an analytical 3D mesh with painter's depth sorting cleanly in 2D Axes."""
    from matplotlib.collections import PolyCollection
    import matplotlib.colors as _mc

    X, Y = _iso_proj(U, V, Z, x0, y0, sx, sy, sz)
    nr, nc = U.shape
    polys, fcols, ecols, depths = [], [], [], []
    norm = _mc.Normalize(vmin=vmin, vmax=vmax)
    ec_rgba = _mc.to_rgba(ec, alpha=wire_alpha)
    light_dir = np.array([-0.50, 0.42, 0.76], dtype=float)
    light_dir = light_dir / float(np.linalg.norm(light_dir))
    view_dir = np.array([0.34, -0.38, 0.86], dtype=float)
    view_dir = view_dir / float(np.linalg.norm(view_dir))
    half_dir = light_dir + view_dir
    half_dir = half_dir / float(np.linalg.norm(half_dir))

    for i in range(nr - 1):
        for j in range(nc - 1):
            poly = [
                (float(X[i, j]), float(Y[i, j])),
                (float(X[i + 1, j]), float(Y[i + 1, j])),
                (float(X[i + 1, j + 1]), float(Y[i + 1, j + 1])),
                (float(X[i, j + 1]), float(Y[i, j + 1])),
            ]
            uc = 0.25 * (float(U[i, j]) + float(U[i + 1, j]) + float(U[i + 1, j + 1]) + float(U[i, j + 1]))
            vc = 0.25 * (float(V[i, j]) + float(V[i + 1, j]) + float(V[i + 1, j + 1]) + float(V[i, j + 1]))
            zc = 0.25 * (float(Z[i, j]) + float(Z[i + 1, j]) + float(Z[i + 1, j + 1]) + float(Z[i, j + 1]))
            depths.append(0.34 * uc - 0.38 * vc + 0.02 * zc)
            polys.append(poly)
            rgba = cmap(norm(zc))
            r_c, g_c, b_c = rgba[0], rgba[1], rgba[2]
            if shade_strength > 0.0:
                du_vec = np.array([float(U[i + 1, j] - U[i, j]), float(V[i + 1, j] - V[i, j]), float(Z[i + 1, j] - Z[i, j])])
                dv_vec = np.array([float(U[i, j + 1] - U[i, j]), float(V[i, j + 1] - V[i, j]), float(Z[i, j + 1] - Z[i, j])])
                n_vec = np.cross(du_vec, dv_vec)
                if n_vec[2] < 0.0:
                    n_vec = -n_vec
                n_vec = n_vec / (float(np.linalg.norm(n_vec)) + 1e-12)
                factor = 1.0 + shade_strength * (float(np.dot(n_vec, light_dir)) - 0.68)
                r_c = min(max(r_c * factor, 0.0), 1.0)
                g_c = min(max(g_c * factor, 0.0), 1.0)
                b_c = min(max(b_c * factor, 0.0), 1.0)
                if spec_strength > 0.0:
                    spec = spec_strength * (max(float(np.dot(n_vec, half_dir)), 0.0) ** 14.0)
                    r_c = min(max(r_c + (1.0 - r_c) * spec, 0.0), 1.0)
                    g_c = min(max(g_c + (1.0 - g_c) * spec, 0.0), 1.0)
                    b_c = min(max(b_c + (1.0 - b_c) * spec, 0.0), 1.0)
            fcols.append((r_c, g_c, b_c, alpha))
            ecols.append(ec_rgba)

    order = np.argsort(depths)
    pc = PolyCollection(
        [polys[k] for k in order],
        facecolors=[fcols[k] for k in order],
        edgecolors=[ecols[k] for k in order],
        linewidths=lw,
        zorder=zorder,
    )
    ax.add_collection(pc)


def generate_positioning_figure(results_dir: Path, out_dir: Path) -> None:
    """Generate borderless Nature-style 2x2 Commutative Duality Atlas (pure vector art + native TikZ typography)."""
    import contourpy
    import matplotlib.pyplot as plt

    aspect = 4.35 / 6.50
    h_cm = 16.51 * aspect
    y_lo_pad = -1.40
    fig, ax, h_coord, _, _ = _new_canvas(aspect)
    ax.set_ylim(y_lo_pad, y_lo_pad + h_coord)
    h_coord = 63.85  # Preserve exact original title anchor at y = 63.00

    tikz_nodes: list[str] = []

    def _to_tex(text: str) -> str:
        s = text.replace("\u00b7", r"\,$\cdot$\,").replace("\u2013", "--").replace("\u2212", "$-$")
        s = s.replace("\u2192", r"$\to$")
        s = s.replace(r"\&", "&").replace("&", r"\&")
        return s

    def _map_fontsize(fs: float) -> tuple[str, str]:
        if fs >= 7.0:
            return "8.8", "10.4"
        if fs >= 5.8:
            return "7.2", "8.6"
        if fs >= 4.95:
            return "6.2", "7.4"
        if fs >= 4.55:
            return "5.7", "6.7"
        return "5.4", "6.3"

    def _anchor_str(ha: str, va: str) -> str:
        vmap = {"top": "north", "bottom": "south", "center": "", "baseline": "base"}
        hmap = {"left": "west", "right": "east", "center": ""}
        parts = [p for p in (vmap.get(va, ""), hmap.get(ha, "")) if p]
        return " ".join(parts) if parts else "center"

    def _record_tex_text(
        x: float,
        y: float,
        s: str,
        fontsize: float = 4.5,
        fontweight: str = "normal",
        style: str = "normal",
        color: str = C_INK,
        ha: str = "center",
        va: str = "center",
        linespacing: float = 1.35,
        bbox: dict[str, Any] | None = None,
        zorder: float = 7,
        **_kw: Any,
    ) -> None:
        del color, linespacing, zorder
        fs_pt, lead_pt = _map_fontsize(float(fontsize))
        anc = _anchor_str(ha, va)
        txt = _to_tex(str(s))
        fstyle_cmd = ""
        if fontweight == "bold" and style == "italic":
            fstyle_cmd = r"\bfseries\itshape"
        elif fontweight == "bold":
            fstyle_cmd = r"\bfseries"
        elif style == "italic":
            fstyle_cmd = r"\itshape"
        if "\n" in txt:
            if fstyle_cmd:
                lines_s = txt.split("\n")
                # Apply style per line only if mixed, or cleanly via TikZ font when uniform
                txt = r"\\".join(lines_s)
            else:
                txt = txt.replace("\n", r"\\")
        x_cm = float(x) * 0.1651
        y_cm = (float(y) - y_lo_pad) * 0.1651
        align_opt = ",align=" + ("left" if ha == "left" else ("right" if ha == "right" else "center"))
        if bbox is not None:
            op = float(bbox.get("alpha", 0.85))
            fill_opt = f",fill=white,fill opacity={max(op, 0.88):.2f},text opacity=1,inner sep=0.9pt"
        else:
            fill_opt = ",inner sep=0.6pt"
        tikz_nodes.append(
            rf"\node[anchor={anc}{align_opt}{fill_opt},font=\fontsize{{{fs_pt}}}{{{lead_pt}}}\selectfont{fstyle_cmd}] at ({x_cm:.4f}cm,{y_cm:.4f}cm) {{{txt}}};"
        )

    ax.text = _record_tex_text  # type: ignore[method-assign]

    # Austere classic academic palette (black + charcoal + 1 deep slate-blue focal + 1 muted rust contrast)
    c_vir = "#1B4F72"      # Deep slate-blue primary (closed loop, V, G_Phi)
    c_vir_dk = "#123650"   # Deep navy-slate (instanton, hero edges, exact BC)
    c_vir_md = "#3B6E8C"   # Mid slate-blue (contours, structural ribs)
    c_vir_lt = "#95B3C6"   # Muted light slate (secondary edges, dotted orbits)
    c_vir_gl = "#DDE7EE"   # Pale neutral slate wash (non-luminous)
    c_ter = "#8C3B2B"      # Muted rust (P_f, partial D, fractures)
    c_ter_dk = "#63281D"   # Deep muted rust (cliff cutaway, cliff contours, ticks)
    c_ter_lt = "#E4C5BE"   # Soft muted clay tint
    c_cob = "#333333"      # Dark charcoal (xi spine, separatrix, STDE)
    c_grp = "#444444"      # Charcoal (trapped SDE, fractured arrows)
    c_gld = "#444444"      # Charcoal micro-accent (zero ornamental gold)
    c_gld_lt = "#CCCCCC"   # Neutral light grey hairline

    # Remove embedded banner title (duplicates LaTeX caption verbatim); keep clean hairline frame guide only.
    y_mh = h_coord - 1.75
    ax.plot([2.2, 37.4], [y_mh, y_mh], color="#E2E8F0", lw=0.35, ls="-", zorder=2)
    ax.plot([62.6, 97.8], [y_mh, y_mh], color="#E2E8F0", lw=0.35, ls="-", zorder=2)

    # Clean hairline structural dividers (zero accent nibs)
    ax.plot([2.2, 37.4], [55.95, 55.95], color="#8B9EB3", lw=0.45, ls="-", zorder=2)
    ax.plot([62.6, 97.8], [55.95, 55.95], color="#8B9EB3", lw=0.45, ls="-", zorder=2)
    ax.plot([2.2, 37.4], [5.35, 5.35], color="#8B9EB3", lw=0.45, ls="-", zorder=2)
    ax.plot([62.6, 97.8], [5.35, 5.35], color="#8B9EB3", lw=0.45, ls="-", zorder=2)

    def _draw_fracture(cx: float, cy: float, ang_deg: float = 25.0) -> None:
        rad = math.radians(ang_deg)
        dx, dy = 0.72 * math.cos(rad), 0.72 * math.sin(rad)
        nx, ny = -0.34 * math.sin(rad), 0.34 * math.cos(rad)
        ax.plot([cx - 0.55 * dx, cx + 0.55 * dx], [cy - 0.55 * dy, cy + 0.55 * dy], color="#FFFFFF", lw=3.0, ls="-", zorder=10.5)
        for sign in (-1.0, 1.0):
            ox, oy = cx + sign * nx, cy + sign * ny
            ax.plot([ox - dx, ox + dx], [oy - dy, oy + dy], color=c_ter, lw=1.25, ls="-", zorder=11)

    def _draw_triad(ox: float, oy: float, sx_t: float, sy_t: float, sz_t: float, z_lbl: str) -> None:
        axes_spec = [
            (_iso_proj(1.0, 0.0, 0.0, 0.0, 0.0, sx_t, sy_t, sz_t), r"$x$", "left", "top"),
            (_iso_proj(0.0, 1.0, 0.0, 0.0, 0.0, sx_t, sy_t, sz_t), r"$t$", "left", "bottom"),
            (_iso_proj(0.0, 0.0, 1.0, 0.0, 0.0, sx_t, sy_t, sz_t), z_lbl, "center", "bottom"),
        ]
        for (dx_a, dy_a), albl, ha_a, va_a in axes_spec:
            ax.annotate("", xy=(ox + dx_a, oy + dy_a), xytext=(ox, oy), arrowprops={"arrowstyle": "-|>", "color": c_grp, "lw": 0.55, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5.0}, zorder=6)
            ax.text(ox + dx_a * 1.16, oy + dy_a * 1.16, albl, fontsize=4.4, style="italic", fontfamily="Times New Roman", color=C_INK, ha=ha_a, va=va_a, zorder=7)

    # =========================================================================
    # Q1 (Top-Left): Path Space (Omega) — Fade-to-White Phase Portrait + U(x)
    # =========================================================================
    ax.text(2.2, 58.3, r"Path space ($\Omega$)", fontsize=6.0, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=7)
    ax.text(37.4, 58.3, "Exact tails, per-query cost", fontsize=4.65, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="bottom", zorder=7)
    ax.text(2.2, 56.5, "SuS · AMS · Freidlin–Wentzell", fontsize=4.75, fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=7)

    x_min, x_max, y_min, y_max = 2.2, 37.4, 40.4, 55.4
    vig_rect = mpatches.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, fc="none", ec="none", zorder=2)
    ax.add_patch(vig_rect)

    ux = np.linspace(-1.62, 1.55, 150)
    vy = np.linspace(-1.25, 1.25, 96)
    Ug, Vg = np.meshgrid(ux, vy)
    Pot = (Ug ** 2 - 1.0) ** 2 + 1.05 * (Vg ** 2)
    Xp = x_min + (Ug - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    Yp = y_min + (Vg - vy[0]) / (vy[-1] - vy[0]) * (y_max - y_min)

    pot_clip = np.clip(Pot, 0.0, 2.8)
    gy_p, gx_p = np.gradient(pot_clip)
    pot_shaded = np.clip(pot_clip + 0.35 * (0.72 * gx_p - 0.69 * gy_p), 0.0, 2.8)
    cmap_om = mcolors.LinearSegmentedColormap.from_list("om_topo", ["#ECEFF2", "#F4F6F8", "#FAFBFD", "#FFFFFF"])
    cf_om = ax.contourf(Xp, Yp, pot_shaded, levels=24, cmap=cmap_om, alpha=0.85, zorder=1)
    cs_om = ax.contour(Xp, Yp, pot_clip, levels=[0.18, 0.45, 0.80, 1.25, 1.80, 2.40], colors="#8C969E", linewidths=0.35, alpha=0.72, zorder=2)
    for col in (cf_om, cs_om):
        col.set_clip_path(vig_rect)

    uq_g = np.linspace(-1.42, 1.32, 14)
    vq_g = np.linspace(-1.00, 1.00, 8)
    Uq_m, Vq_m = np.meshgrid(uq_g, vq_g)
    mask_in = Uq_m <= 0.98
    fx_q = -4.0 * Uq_m * (Uq_m ** 2 - 1.0)
    fy_q = -2.1 * Vq_m
    mag_q = np.hypot(fx_q, fy_q) + 1e-6
    Xq_p = x_min + (Uq_m[mask_in] - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    Yq_p = y_min + (Vq_m[mask_in] - vy[0]) / (vy[-1] - vy[0]) * (y_max - y_min)
    qv_om = ax.quiver(
        Xq_p, Yq_p, fx_q[mask_in] / mag_q[mask_in], fy_q[mask_in] / mag_q[mask_in],
        color="#56697F", alpha=0.36, scale=32.0, width=0.0020, headwidth=3.2, headlength=4.0, zorder=2.5,
    )
    qv_om.set_clip_path(vig_rect)

    # Crisp Tufte bottom-left L-axis arrows (no top or right enclosing borders)
    ax.annotate("", xy=(x_min, y_max), xytext=(x_min, y_min), arrowprops={"arrowstyle": "-|>", "color": "#56697F", "lw": 0.55, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.2}, zorder=6.5)
    ax.annotate("", xy=(x_max, y_min), xytext=(x_min, y_min), arrowprops={"arrowstyle": "-|>", "color": "#56697F", "lw": 0.55, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.2}, zorder=6.5)

    u_bd = 1.02
    x_bd_line = x_min + (u_bd - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    ax.plot([x_bd_line, x_bd_line], [y_min + 0.25, y_max - 0.25], color=c_ter, lw=1.05, ls="--", zorder=4)
    ax.text(x_bd_line + 0.45, y_max - 0.55, r"$\partial D$", fontsize=5.0, fontfamily="Times New Roman", color=C_INK, ha="left", va="top", zorder=6)

    y_mid_p = 0.5 * (y_min + y_max)
    y_flux = np.linspace(y_min + 0.55, y_max - 0.55, 68)
    x_flux = x_bd_line + 4.10 * np.exp(-((y_flux - y_mid_p) / 1.50) ** 2)
    ax.fill_betweenx(y_flux, x_bd_line, x_flux, fc=c_vir_gl, ec="none", alpha=0.52, zorder=3.5)
    ax.plot(x_flux, y_flux, color=c_vir_dk, lw=0.68, ls="-", zorder=4.2)
    ax.plot([x_bd_line, x_bd_line + 4.10], [y_mid_p, y_mid_p], color=c_vir_dk, lw=0.42, ls=":", zorder=4.4)
    ax.scatter([x_bd_line + 4.10], [y_mid_p], s=6.5, fc=c_vir_dk, ec="#FFFFFF", lw=0.28, zorder=5.2)
    for dy_ex in (-0.85, 0.85):
        x_ex_end = x_bd_line + 4.10 * math.exp(-((dy_ex / 1.50) ** 2))
        ax.annotate("", xy=(x_ex_end, y_mid_p + dy_ex), xytext=(x_bd_line + 0.05, y_mid_p), arrowprops={"arrowstyle": "-", "color": c_vir_dk, "lw": 0.42, "ls": ":", "alpha": 0.58, "connectionstyle": f"arc3,rad={-0.18 if dy_ex > 0 else 0.18}", "shrinkA": 0, "shrinkB": 0}, zorder=4.5)
        ax.scatter([x_ex_end], [y_mid_p + dy_ex], s=3.4, fc=c_vir_dk, ec="#FFFFFF", lw=0.18, zorder=5.1)
    ax.text(x_bd_line + 0.45, y_min + 0.55, r"$p(x_{\tau_D})$", fontsize=4.25, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", bbox={"boxstyle": "square,pad=0.08", "fc": "#FFFFFF", "ec": "none", "alpha": 0.88}, zorder=6)

    x_eq_p = x_min + (-1.0 - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    x_sad_p = x_min + (0.0 - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    for x_reg in (x_eq_p, x_sad_p, x_bd_line):
        ax.plot([x_reg, x_reg], [y_min, y_min - 0.42], color="#8B9EB3", lw=0.48, ls="-", zorder=6.2)
    ax.plot([x_sad_p, x_sad_p], [y_min + 0.25, y_max - 0.25], color=c_cob, lw=0.62, ls=":", alpha=0.75, zorder=3.8)
    ax.annotate("", xy=(x_sad_p, y_mid_p + 1.15), xytext=(x_sad_p, y_mid_p + 3.45), arrowprops={"arrowstyle": "-|>", "color": c_cob, "lw": 0.68, "alpha": 0.80, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.4}, zorder=4.6)
    ax.annotate("", xy=(x_sad_p, y_mid_p - 1.15), xytext=(x_sad_p, y_mid_p - 3.45), arrowprops={"arrowstyle": "-|>", "color": c_cob, "lw": 0.68, "alpha": 0.80, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.4}, zorder=4.6)
    ax.text(x_sad_p - 0.40, y_min + 0.55, "separatrix", fontsize=4.2, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="bottom", bbox={"boxstyle": "square,pad=0.08", "fc": "#FFFFFF", "ec": "none", "alpha": 0.88}, zorder=6)
    ax.scatter([x_eq_p], [y_mid_p], s=26, fc="#FFFFFF", ec="none", alpha=0.65, zorder=6.0)
    ax.scatter([x_eq_p], [y_mid_p], s=18, fc="#FFFFFF", ec=c_grp, lw=0.95, zorder=6.2)
    ax.text(x_eq_p - 0.55, y_mid_p - 2.65, r"$x_{\mathrm{eq}}$", fontsize=4.65, fontfamily="Times New Roman", color=C_INK, ha="right", va="top", bbox={"boxstyle": "square,pad=0.08", "fc": "#FFFFFF", "ec": "none", "alpha": 0.88}, zorder=6)
    ax.scatter([x_sad_p], [y_mid_p], s=15, color=c_cob, lw=0.85, marker="x", zorder=5)
    ax.text(x_sad_p + 0.45, y_mid_p + 1.85, r"$x_{\mathrm{sad}}$", fontsize=4.65, fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", bbox={"boxstyle": "square,pad=0.08", "fc": "#FFFFFF", "ec": "none", "alpha": 0.88}, zorder=6)

    el_out = mpatches.Ellipse((x_eq_p, y_mid_p), width=4.6, height=4.4, fc="#B8C7D9", ec="none", alpha=0.24, zorder=2.7)
    el_in = mpatches.Ellipse((x_eq_p, y_mid_p), width=2.6, height=2.5, fc="#8B9EB3", ec="none", alpha=0.18, zorder=2.8)
    ax.add_patch(el_out)
    ax.add_patch(el_in)
    el_out.set_clip_path(vig_rect)
    el_in.set_clip_path(vig_rect)

    rng = np.random.default_rng(42)
    n_steps = 54
    dt = 0.052
    for idx_tr in range(28):
        u_p, v_p = -1.0, float(rng.normal(0.0, 0.08))
        us_t, vs_t = [u_p], [v_p]
        for _k in range(n_steps):
            u_p = u_p + (-4.0 * u_p * (u_p ** 2 - 1.0)) * dt + 0.34 * math.sqrt(dt) * float(rng.normal())
            v_p = v_p + (-2.1 * v_p) * dt + 0.34 * math.sqrt(dt) * float(rng.normal())
            u_p = max(min(u_p, 0.28), -1.52)
            v_p = max(min(v_p, 1.12), -1.12)
            us_t.append(u_p)
            vs_t.append(v_p)
        tx = x_min + (np.array(us_t) - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
        ty = y_min + (np.array(vs_t) - vy[0]) / (vy[-1] - vy[0]) * (y_max - y_min)
        if idx_tr < 22:
            ax.plot(tx, ty, color="#536880", lw=0.28, ls="-", alpha=0.24, zorder=3.0)
        else:
            ax.plot(tx, ty, color="#2B3D52", lw=0.38, ls="-", alpha=0.46, zorder=3.2)

    ts_esc = np.linspace(0.0, 1.0, 60)
    u_esc = -1.0 + (u_bd + 1.0) * ts_esc
    v_esc = 0.06 * np.sin(np.pi * ts_esc) + 0.03 * np.sin(3.0 * np.pi * ts_esc)
    x_esc = x_min + (u_esc - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    y_esc = y_min + (v_esc - vy[0]) / (vy[-1] - vy[0]) * (y_max - y_min)
    w_tube = 0.52 + 0.52 * (u_esc ** 2)
    ax.fill_between(x_esc, y_esc - w_tube, y_esc + w_tube, fc=c_vir_gl, ec="none", alpha=0.28, zorder=4)
    pinch_s = (0.55 + 0.45 * (u_esc ** 2)) * np.sin(np.pi * ts_esc)
    for dv_e, al_e in ((-0.13, 0.45), (-0.06, 0.65), (0.06, 0.65), (0.13, 0.45)):
        ye_sub = y_min + ((v_esc + dv_e * pinch_s) - vy[0]) / (vy[-1] - vy[0]) * (y_max - y_min)
        ax.plot(x_esc, ye_sub, color=c_vir, lw=0.48, ls="-", alpha=al_e, zorder=4.5)
    s_wf = np.linspace(-1.0, 1.0, 15)
    for k_wf in (12, 23, 35, 47):
        dx_w = float(x_esc[k_wf + 1] - x_esc[k_wf - 1])
        dy_w = float(y_esc[k_wf + 1] - y_esc[k_wf - 1])
        norm_w = math.hypot(dx_w, dy_w) + 1e-9
        tx_w, ty_w = dx_w / norm_w, dy_w / norm_w
        nx_w, ny_w = -ty_w, tx_w
        half_w = 0.78 * float(w_tube[k_wf])
        x_wf = float(x_esc[k_wf]) + s_wf * half_w * nx_w + 0.16 * (1.0 - s_wf ** 2) * tx_w
        y_wf = float(y_esc[k_wf]) + s_wf * half_w * ny_w + 0.16 * (1.0 - s_wf ** 2) * ty_w
        ax.plot(x_wf, y_wf, color=c_vir_md, lw=0.42, ls="-", alpha=0.48, zorder=4.65)
    ax.plot(x_esc[:-2], y_esc[:-2], color=c_vir_dk, lw=1.22, ls="-", zorder=5)
    for k_chev in (18, 38):
        ax.annotate("", xy=(float(x_esc[k_chev + 1]), float(y_esc[k_chev + 1])), xytext=(float(x_esc[k_chev - 2]), float(y_esc[k_chev - 2])), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 0.95, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5.2}, zorder=5.5)
    ax.annotate("", xy=(float(x_esc[-1]), float(y_esc[-1])), xytext=(float(x_esc[-5]), float(y_esc[-5])), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 1.12, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6.5}, zorder=6)

    ax.add_patch(mpatches.Rectangle((x_min + 0.55, y_max - 2.95), 7.8, 2.45, fc="#FFFFFF", ec="none", alpha=0.84, zorder=6.6))
    ax.plot([x_min + 0.85, x_min + 2.55], [y_max - 1.1, y_max - 1.1], color=c_grp, lw=0.65, ls="-", zorder=7)
    ax.text(x_min + 2.85, y_max - 1.1, "trapped SDE", fontsize=4.2, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=7)
    ax.plot([x_min + 0.85, x_min + 2.55], [y_max - 2.35, y_max - 2.35], color=c_vir_dk, lw=1.08, ls="-", zorder=7)
    ax.text(x_min + 2.85, y_max - 2.35, "instanton", fontsize=4.2, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=7)

    # Frameless Aligned 1D Double-Well Potential Barrier Cross-Section U(x)
    y_u_min, y_u_max = 35.4, 39.6
    u_1d = np.linspace(ux[0], ux[-1], 150)
    pot_1d = np.clip((u_1d ** 2 - 1.0) ** 2, 0.0, 2.2) / 2.2
    x_1d = x_min + (u_1d - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    y_base_u = y_u_min + 0.45
    y_top_u = y_u_max - 0.45
    y_curve_u = y_base_u + pot_1d * (y_top_u - y_base_u)
    ax.plot([x_min, x_max], [y_base_u, y_base_u], color="#8C969E", lw=0.48, ls="-", zorder=2.2)
    ax.fill_between(x_1d, y_base_u, y_curve_u, fc="#F0F2F4", ec="none", alpha=0.80, zorder=2.5)
    ax.plot(x_1d, y_curve_u, color=c_grp, lw=0.88, ls="-", zorder=3)
    ax.plot([x_bd_line, x_bd_line], [y_base_u - 0.15, y_top_u + 0.20], color=c_ter, lw=0.90, ls="--", zorder=4)
    y_sad_u = y_base_u + (1.0 / 2.2) * (y_top_u - y_base_u)
    ax.fill_between(x_1d, y_base_u, np.minimum(y_curve_u, y_sad_u), fc="#E2E6EA", ec="none", alpha=0.60, zorder=2.6)
    mask_fail = u_1d >= u_bd
    ax.fill_between(x_1d[mask_fail], y_base_u, y_curve_u[mask_fail], fc="#F3E8E6", ec="none", alpha=0.65, zorder=2.7)
    u_boltz = np.linspace(-1.38, -0.62, 40)
    x_boltz = x_min + (u_boltz - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    y_boltz_base = y_base_u + (np.clip((u_boltz ** 2 - 1.0) ** 2, 0.0, 2.2) / 2.2) * (y_top_u - y_base_u)
    y_boltz_top = y_boltz_base + 0.92 * np.exp(-((u_boltz + 1.0) / 0.16) ** 2)
    ax.fill_between(x_boltz, y_boltz_base, y_boltz_top, fc="#4A5E75", ec="none", alpha=0.32, zorder=3.2)
    ax.plot(x_boltz, y_boltz_top, color="#334155", lw=0.52, ls="-", alpha=0.74, zorder=3.4)
    ax.plot([x_eq_p, x_eq_p], [y_min - 0.42, y_base_u + 0.16], color="#8B9EB3", lw=0.40, ls=":", alpha=0.55, zorder=3.4)
    ax.plot([x_sad_p, x_sad_p], [y_min - 0.42, y_sad_u + 0.15], color=c_cob, lw=0.40, ls=":", alpha=0.55, zorder=3.4)
    ax.plot([x_eq_p, x_sad_p + 0.3], [y_base_u, y_base_u], color="#56697F", lw=0.45, ls=":", zorder=3.5)
    ax.plot([x_eq_p, x_sad_p], [y_sad_u, y_sad_u], color=c_cob, lw=0.44, ls=":", alpha=0.68, zorder=3.6)
    ax.annotate("", xy=(x_sad_p, y_sad_u), xytext=(x_sad_p, y_base_u), arrowprops={"arrowstyle": "<->", "color": c_cob, "lw": 0.65, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.2}, zorder=5)
    ax.text(x_sad_p + 0.55, 0.5 * (y_base_u + y_sad_u), r"$\Delta U$", fontsize=4.35, fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=6)
    ax.scatter([x_eq_p], [y_base_u + 0.16], s=11.5, fc=c_grp, ec="#FFFFFF", lw=0.42, zorder=5)
    ax.scatter([x_sad_p], [y_sad_u], s=9.5, color=c_cob, lw=0.72, marker="x", zorder=5.2)
    ax.annotate("", xy=(x_sad_p - 0.55, y_sad_u + 0.30), xytext=(x_eq_p + 0.65, y_base_u + 0.35), arrowprops={"arrowstyle": "-|>", "color": c_vir, "lw": 0.68, "connectionstyle": "arc3,rad=-0.18", "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.5}, zorder=5.2)
    ax.annotate("", xy=(x_bd_line + 1.15, y_base_u + 0.55), xytext=(x_sad_p + 0.45, y_sad_u + 0.28), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 0.60, "ls": "--", "alpha": 0.78, "connectionstyle": "arc3,rad=-0.16", "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.2}, zorder=5.2)
    ax.scatter([x_bd_line], [y_base_u + 0.68], s=8.0, fc="#FFFFFF", ec=c_vir_dk, lw=0.68, zorder=5.6)
    ax.scatter([x_bd_line], [y_base_u + 0.68], s=2.4, fc=c_gld, ec="none", zorder=5.7)
    ax.text(x_eq_p, y_u_max - 0.35, r"$U(x)$", fontsize=4.4, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", zorder=6)
    x_right_w = x_min + (0.50 - ux[0]) / (ux[-1] - ux[0]) * (x_max - x_min)
    ax.text(x_right_w, y_u_max - 0.38, "Kramers barrier", fontsize=4.15, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", zorder=6)

    # =========================================================================
    # Q2 (Bottom-Left): Linear Probability Space (P_f) + Borderless Inset
    # =========================================================================
    x0_l, y0_l, sx_l, sy_l, sz_l = 16.2, 13.0, 8.6, 4.5, 5.55
    u_pf = np.linspace(-1.0, 1.0, 52)
    v_pf = np.linspace(-1.0, 1.0, 52)
    Ub, Vb = np.meshgrid(u_pf, v_pf, indexing="ij")
    Zb = np.exp(-((1.0 - Ub) / 0.16) ** 2)

    # Subtle flat neutral base shadow under probability cliff
    xb_lsh, yb_lsh = _iso_proj(np.array([-1.0, 1.0, 1.0, -1.0]), np.array([-1.0, -1.0, 1.0, 1.0]), np.zeros(4), x0_l, y0_l, sx_l, sy_l, sz_l)
    ax.add_patch(mpatches.Polygon(np.column_stack([xb_lsh, yb_lsh]), closed=True, fc="#F2F2F2", ec="none", alpha=0.55, zorder=0.8))

    for g_val in np.linspace(-1.0, 1.0, 5):
        xg1, yg1 = _iso_proj(np.array([-1.0, 1.0]), np.array([g_val, g_val]), np.zeros(2), x0_l, y0_l, sx_l, sy_l, sz_l)
        xg2, yg2 = _iso_proj(np.array([g_val, g_val]), np.array([-1.0, 1.0]), np.zeros(2), x0_l, y0_l, sx_l, sy_l, sz_l)
        ax.plot(xg1, yg1, color="#E4E7EA", lw=0.35, ls="-", zorder=1)
        ax.plot(xg2, yg2, color="#E4E7EA", lw=0.35, ls="-", zorder=1)

    v_rim = np.linspace(-1.0, 1.0, 48)
    xr_top, yr_top = _iso_proj(np.ones_like(v_rim), v_rim, np.ones_like(v_rim), x0_l, y0_l, sx_l, sy_l, sz_l)
    xr_bot, yr_bot = _iso_proj(np.ones_like(v_rim), v_rim, np.zeros_like(v_rim), x0_l, y0_l, sx_l, sy_l, sz_l)
    skirt_pf = np.vstack([np.column_stack([xr_top, yr_top]), np.column_stack([xr_bot[::-1], yr_bot[::-1]])])
    ax.add_patch(mpatches.Polygon(skirt_pf, closed=True, fc="#EFE5E2", ec="#8C6156", lw=0.45, alpha=0.72, zorder=1.5))
    for vr_rib in (-0.6, -0.2, 0.2, 0.6):
        xrb_t, yrb_t = _iso_proj(1.0, vr_rib, 1.0, x0_l, y0_l, sx_l, sy_l, sz_l)
        xrb_b, yrb_b = _iso_proj(1.0, vr_rib, 0.0, x0_l, y0_l, sx_l, sy_l, sz_l)
        ax.plot([float(xrb_t), float(xrb_b)], [float(yrb_t), float(yrb_b)], color="#8C6156", lw=0.32, ls="-", alpha=0.58, zorder=1.8)
    xr_mid, yr_mid = _iso_proj(np.ones_like(v_rim), v_rim, np.full_like(v_rim, 0.5), x0_l, y0_l, sx_l, sy_l, sz_l)
    ax.plot(xr_mid, yr_mid, color="#8C6156", lw=0.30, ls=":", alpha=0.58, zorder=1.9)

    cmap_pf = mcolors.LinearSegmentedColormap.from_list("pf_c", ["#FAFAFA", "#EFE5E2", "#C48A7E", "#8C3B2B"])
    _draw_iso_surface(ax, Ub, Vb, Zb, x0_l, y0_l, sx_l, sy_l, sz_l, cmap_pf, 0.0, 1.0, ec="#8C6156", lw=0.09, alpha=0.96, zorder=2, wire_alpha=0.16, shade_strength=0.14, spec_strength=0.0)

    xf_s, yf_s = _iso_proj(u_pf, np.full_like(u_pf, -1.0), Zb[:, 0], x0_l, y0_l, sx_l, sy_l, sz_l)
    xf_b, yf_b = _iso_proj(u_pf, np.full_like(u_pf, -1.0), np.zeros_like(u_pf), x0_l, y0_l, sx_l, sy_l, sz_l)
    mask_bl = u_pf >= 0.45
    bl_slice = np.vstack([np.column_stack([xf_s[mask_bl], yf_s[mask_bl]]), np.column_stack([xf_b[mask_bl][::-1], yf_b[mask_bl][::-1]])])
    ax.add_patch(mpatches.Polygon(bl_slice, closed=True, fc=c_ter_lt, ec="none", alpha=0.45, zorder=2.6))
    ax.plot(xf_s, yf_s, color=c_ter_dk, lw=1.10, ls="-", zorder=4.5)

    ax.plot(xr_top, yr_top, color=c_ter, lw=1.20, ls="-", zorder=4)
    for z_ct in (0.55, 0.80, 0.94):
        x_ct, y_ct = _iso_proj(1.0, -1.0, z_ct, x0_l, y0_l, sx_l, sy_l, sz_l)
        ax.plot([float(x_ct), float(x_ct) + 0.40], [float(y_ct), float(y_ct)], color=c_ter_dk, lw=0.48, ls="-", alpha=0.72, zorder=4.6)
    x_cp, y_cp = _iso_proj(1.0, -1.0, 1.0, x0_l, y0_l, sx_l, sy_l, sz_l)
    ax.scatter([float(x_cp)], [float(y_cp)], s=8.0, fc=c_ter, ec="#FFFFFF", lw=0.35, zorder=5.2)
    th_dz = np.linspace(0.0, 2.0 * np.pi, 64)
    u_dz = -0.50 + 0.36 * np.cos(th_dz)
    v_dz = 0.0 + 0.58 * np.sin(th_dz)
    z_dz = np.exp(-((1.0 - u_dz) / 0.16) ** 2) + 0.01
    xd_dz, yd_dz = _iso_proj(u_dz, v_dz, z_dz, x0_l, y0_l, sx_l, sy_l, sz_l)
    ax.add_patch(mpatches.Polygon(np.column_stack([xd_dz, yd_dz]), closed=True, fc="#DCE5EF", ec="none", alpha=0.14, zorder=3.4))
    ax.plot(xd_dz, yd_dz, color="#8B9EB3", lw=0.44, ls=":", alpha=0.72, zorder=3.5)
    for u_tk_z, v_tk_z in ((-0.62, 0.16), (-0.42, -0.18), (-0.54, 0.02), (-0.36, 0.24)):
        z_tk_z = math.exp(-((1.0 - u_tk_z) / 0.16) ** 2) + 0.015
        xt_z, yt_z = _iso_proj(u_tk_z, v_tk_z, z_tk_z, x0_l, y0_l, sx_l, sy_l, sz_l)
        ax.plot([float(xt_z) - 0.36, float(xt_z) + 0.36], [float(yt_z), float(yt_z)], color="#7D8FA3", lw=0.40, ls="-", alpha=0.55, zorder=3.6)
    cg_b = contourpy.contour_generator(x=u_pf, y=v_pf, z=Zb.T)
    for lvl in (0.12, 0.30, 0.50, 0.70, 0.88):
        for seg in cg_b.lines(lvl):
            xc, yc = _iso_proj(seg[:, 0], seg[:, 1], np.full(len(seg), lvl), x0_l, y0_l, sx_l, sy_l, sz_l)
            ax.plot(xc, yc, color=c_ter_dk, lw=0.38, ls="-", alpha=0.65, zorder=3)

    u_dots = np.array([-0.82, -0.66, -0.50, -0.32, -0.76, -0.58, -0.38, -0.18, -0.68, -0.44, -0.24, -0.60, -0.48, -0.28, -0.14, -0.72])
    v_dots = np.array([-0.62, 0.44, -0.24, 0.62, 0.16, -0.74, 0.46, -0.44, -0.14, 0.20, -0.66, 0.74, 0.04, -0.36, 0.28, -0.30])
    z_dots = np.exp(-((1.0 - u_dots) / 0.16) ** 2) + 0.02
    xd, yd = _iso_proj(u_dots, v_dots, z_dots, x0_l, y0_l, sx_l, sy_l, sz_l)
    ax.scatter(xd, yd, s=7.0, fc="#56697F", ec="#FFFFFF", lw=0.25, alpha=0.84, zorder=4)
    for idx_dead in (0, 2, 5, 8, 12):
        xdd, ydd = float(xd[idx_dead]), float(yd[idx_dead])
        ax.plot([xdd - 0.42, xdd + 0.42], [ydd, ydd], color="#8B9EB3", lw=0.34, ls="-", alpha=0.58, zorder=3.7)
        ax.plot([xdd, xdd], [ydd - 0.34, ydd + 0.34], color="#8B9EB3", lw=0.34, ls="-", alpha=0.58, zorder=3.7)

    x_flt, y_flt = _iso_proj(-0.54, 0.22, 0.05, x0_l, y0_l, sx_l, sy_l, sz_l)
    ax.text(6.8, 21.85, "Vanishing", fontsize=4.45, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=7)
    ax.text(6.8, 20.05, r"$\nabla_x P_f$", fontsize=4.45, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=7)
    ax.annotate("", xy=(float(x_flt), float(y_flt)), xytext=(7.4, 19.75), arrowprops={"arrowstyle": "->", "color": c_grp, "lw": 0.55, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.8}, zorder=6)

    x_bl_t, y_bl_t = _iso_proj(0.84, -1.0, 0.36, x0_l, y0_l, sx_l, sy_l, sz_l)
    x_bl_0, y_bl_0 = _iso_proj(0.58, -1.0, 0.0, x0_l, y0_l, sx_l, sy_l, sz_l)
    x_bl_1, y_bl_1 = _iso_proj(1.00, -1.0, 0.0, x0_l, y0_l, sx_l, sy_l, sz_l)
    ax.annotate("", xy=(float(x_bl_1), float(y_bl_1) - 0.35), xytext=(float(x_bl_0), float(y_bl_0) - 0.35), arrowprops={"arrowstyle": "<->", "color": c_ter_dk, "lw": 0.58, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.2}, zorder=5.2)
    ax.text(23.0, 9.05, "boundary\nlayer", fontsize=4.2, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="top", linespacing=1.48, zorder=7)
    ax.annotate("", xy=(float(x_bl_t), float(y_bl_t)), xytext=(22.65, 8.85), arrowprops={"arrowstyle": "->", "color": c_ter_dk, "lw": 0.50, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.4}, zorder=6)

    x_bd_l, y_bd_l = _iso_proj(1.0, -0.35, 0.0, x0_l, y0_l, sx_l, sy_l, sz_l)
    ax.text(float(x_bd_l) + 0.65, float(y_bd_l) - 0.15, r"$\partial D$", fontsize=5.0, fontfamily="Times New Roman", color=C_INK, ha="left", va="top", zorder=6)
    _draw_triad(3.0, 8.8, 1.8, 1.4, 1.6, r"$P_f$")

    # Borderless Tufte Micro-Plot: Scale Collapse
    ix1, iy1, iw1, ih1 = 28.4, 19.3, 9.2, 6.5
    ax.text(ix1 + 0.5 * iw1, iy1 + ih1 + 0.10, "Scale collapse", fontsize=4.3, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", zorder=7)
    ax.annotate("", xy=(ix1 + 0.9, iy1 + ih1 - 1.5), xytext=(ix1 + 0.9, iy1 + 1.0), arrowprops={"arrowstyle": "-|>", "color": "#56697F", "lw": 0.52, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 3.8}, zorder=6)
    ax.annotate("", xy=(ix1 + iw1 - 0.4, iy1 + 1.0), xytext=(ix1 + 0.9, iy1 + 1.0), arrowprops={"arrowstyle": "-|>", "color": "#56697F", "lw": 0.52, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 3.8}, zorder=6)
    xs_in1 = np.linspace(0.0, 1.0, 48)
    ypf_in = np.exp(-((1.0 - xs_in1) / 0.14) ** 2)
    yv_in = 1.0 - xs_in1 ** 1.25
    xplot1 = ix1 + 1.0 + xs_in1 * (iw1 - 1.8)
    yplot_pf = iy1 + 1.05 + ypf_in * (ih1 - 3.0)
    yplot_v = iy1 + 1.05 + yv_in * (ih1 - 3.0)
    ax.fill_between(xplot1, iy1 + 1.05, yplot_v, fc=c_vir_gl, ec="none", alpha=0.25, zorder=6.05)
    ax.fill_between(xplot1, iy1 + 1.05, yplot_pf, fc=c_ter_lt, ec="none", alpha=0.38, zorder=6.2)
    ax.plot([ix1 + 0.9, float(xplot1[-1])], [iy1 + ih1 - 1.95, iy1 + ih1 - 1.95], color="#B8C0C8", lw=0.38, ls=":", zorder=6.1)
    ax.plot([float(xplot1[-1]), float(xplot1[-1])], [iy1 + 1.0, iy1 + ih1 - 1.8], color=c_ter, lw=0.52, ls="--", alpha=0.75, zorder=6.4)
    ax.plot(xplot1, yplot_v, color=c_vir, lw=0.92, ls="-", zorder=6.5)
    ax.plot(xplot1, yplot_pf, color=c_ter, lw=0.95, ls="-", zorder=6.6)
    ax.scatter([float(xplot1[-1])], [float(yplot_pf[-1])], s=6.0, fc=c_ter, ec="#FFFFFF", lw=0.25, zorder=6.8)
    ax.scatter([float(xplot1[-1])], [iy1 + 1.05], s=6.0, fc=c_vir, ec="#FFFFFF", lw=0.25, zorder=6.8)
    ax.text(ix1 + 3.0, iy1 + ih1 - 2.20, r"$V$", fontsize=4.15, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="top", bbox={"boxstyle": "square,pad=0.04", "fc": "#FFFFFF", "ec": "none", "alpha": 0.85}, zorder=7)
    ax.text(ix1 + iw1 - 1.65, iy1 + 2.85, r"$P_f$", fontsize=4.15, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="bottom", zorder=7)
    ax.text(float(xplot1[-1]), iy1 + 0.55, r"$\partial D$", fontsize=3.85, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", zorder=7)

    ax.text(2.2, 3.35, r"Linear probability space ($P_f$)", fontsize=6.0, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=7)
    ax.text(37.4, 3.35, "Tail & gradient collapse", fontsize=4.65, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="bottom", zorder=7)
    ax.text(2.2, 1.65, "DeepONet · PI-DeepONet · DONIS · MV-DeepONet", fontsize=5.2, fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=7)

    # =========================================================================
    # Q3 (Bottom-Right): Multi-Sheet Action Manifold (V) + Borderless Inset
    # =========================================================================
    x0_r, y0_r, sx_r, sy_r, sz_r = 79.4, 12.0, 8.6, 4.6, 6.0
    u_t = np.linspace(-1.0, 1.0, 52)
    v_t = np.linspace(-1.0, 1.0, 52)
    Ut, Vt = np.meshgrid(u_t, v_t, indexing="ij")
    phi = 0.5 * (1.0 - Ut)
    V1 = phi * (0.85 + 1.15 * (Vt + 0.56) ** 2)
    V2 = phi * (0.85 + 1.15 * (Vt - 0.56) ** 2)
    tau_lse = 0.14
    Z_raw = -tau_lse * np.log(np.exp(-V1 / tau_lse) + np.exp(-V2 / tau_lse))
    Zt = np.maximum(Z_raw - Z_raw[-1:, :], 0.0)
    z_scale = float(Zt.max())
    Zt_n = Zt / max(z_scale, 1e-6)

    # Subtle neutral base shadow under raised action manifold
    xb_sh, yb_sh = _iso_proj(np.array([-1.0, 1.0, 1.0, -1.0]), np.array([-1.0, -1.0, 1.0, 1.0]), np.zeros(4), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.add_patch(mpatches.Polygon(np.column_stack([xb_sh, yb_sh]), closed=True, fc="#F2F2F2", ec="none", alpha=0.55, zorder=0.8))

    for g_val in np.linspace(-1.0, 1.0, 5):
        xg1, yg1 = _iso_proj(np.array([-1.0, 1.0]), np.array([g_val, g_val]), np.zeros(2), x0_r, y0_r, sx_r, sy_r, sz_r)
        xg2, yg2 = _iso_proj(np.array([g_val, g_val]), np.array([-1.0, 1.0]), np.zeros(2), x0_r, y0_r, sx_r, sy_r, sz_r)
        ax.plot(xg1, yg1, color="#E4E7EA", lw=0.35, ls="-", zorder=1)
        ax.plot(xg2, yg2, color="#E4E7EA", lw=0.35, ls="-", zorder=1)

    xl_top, yl_top = _iso_proj(np.full_like(v_t, -1.0), v_t, Zt_n[0, :], x0_r, y0_r, sx_r, sy_r, sz_r)
    xl_bot, yl_bot = _iso_proj(np.full_like(v_t, -1.0), v_t, np.zeros_like(v_t), x0_r, y0_r, sx_r, sy_r, sz_r)
    skirt_v = np.vstack([np.column_stack([xl_top, yl_top]), np.column_stack([xl_bot[::-1], yl_bot[::-1]])])
    ax.add_patch(mpatches.Polygon(skirt_v, closed=True, fc="#E4ECF1", ec=c_vir_md, lw=0.42, alpha=0.65, zorder=1.5))
    for vr_s in (-0.6, -0.2, 0.2, 0.6):
        zv_s = float(-tau_lse * math.log(math.exp(-((0.85 + 1.15 * (vr_s + 0.56) ** 2)) / tau_lse) + math.exp(-((0.85 + 1.15 * (vr_s - 0.56) ** 2)) / tau_lse))) / max(z_scale, 1e-6)
        xvs_t, yvs_t = _iso_proj(-1.0, vr_s, max(zv_s, 0.0), x0_r, y0_r, sx_r, sy_r, sz_r)
        xvs_b, yvs_b = _iso_proj(-1.0, vr_s, 0.0, x0_r, y0_r, sx_r, sy_r, sz_r)
        ax.plot([float(xvs_t), float(xvs_b)], [float(yvs_t), float(yvs_b)], color=c_vir_md, lw=0.30, ls="-", alpha=0.54, zorder=1.8)
    xl_mid, yl_mid = _iso_proj(np.full_like(v_t, -1.0), v_t, 0.5 * Zt_n[0, :], x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.plot(xl_mid, yl_mid, color=c_vir_md, lw=0.30, ls=":", alpha=0.54, zorder=1.9)

    cmap_v = mcolors.LinearSegmentedColormap.from_list("v_c", ["#F9FBFD", "#DCE7EE", "#6892AD", "#1B4F72"])
    _draw_iso_surface(ax, Ut, Vt, Zt_n, x0_r, y0_r, sx_r, sy_r, sz_r, cmap_v, 0.0, 1.0, ec=c_vir_md, lw=0.09, alpha=0.96, zorder=2, wire_alpha=0.16, shade_strength=0.14, spec_strength=0.0)

    xf_v, yf_v = _iso_proj(u_t, np.full_like(u_t, -1.0), Zt_n[:, 0], x0_r, y0_r, sx_r, sy_r, sz_r)
    xf_vb, yf_vb = _iso_proj(u_t, np.full_like(u_t, -1.0), np.zeros_like(u_t), x0_r, y0_r, sx_r, sy_r, sz_r)
    cut_v = np.vstack([np.column_stack([xf_v, yf_v]), np.column_stack([xf_vb[::-1], yf_vb[::-1]])])
    ax.add_patch(mpatches.Polygon(cut_v, closed=True, fc="#E4ECF1", ec="none", alpha=0.50, zorder=1.7))
    for u_rib_c in (-0.50, 0.00, 0.50):
        z_rc = float(-tau_lse * math.log(math.exp(-(0.5 * (1.0 - u_rib_c) * (0.85 + 1.15 * (-1.0 + 0.56) ** 2)) / tau_lse) + math.exp(-(0.5 * (1.0 - u_rib_c) * (0.85 + 1.15 * (-1.0 - 0.56) ** 2)) / tau_lse)))
        z_rc_n = max(z_rc, 0.0) / max(z_scale, 1e-6)
        xrc_t, yrc_t = _iso_proj(u_rib_c, -1.0, z_rc_n, x0_r, y0_r, sx_r, sy_r, sz_r)
        xrc_b, yrc_b = _iso_proj(u_rib_c, -1.0, 0.0, x0_r, y0_r, sx_r, sy_r, sz_r)
        ax.plot([float(xrc_t), float(xrc_b)], [float(yrc_t), float(yrc_b)], color=c_vir_md, lw=0.28, ls="-", alpha=0.46, zorder=1.85)
    ax.plot(xf_v, yf_v, color=c_vir_dk, lw=0.92, ls="-", zorder=4.4)

    cg_t = contourpy.contour_generator(x=u_t, y=v_t, z=Zt_n.T)
    for lvl_fl in (0.26, 0.54, 0.82):
        for seg in cg_t.lines(lvl_fl):
            xf_fl, yf_fl = _iso_proj(seg[:, 0], seg[:, 1], np.zeros(len(seg)), x0_r, y0_r, sx_r, sy_r, sz_r)
            ax.plot(xf_fl, yf_fl, color=c_vir_lt, lw=0.34, ls="-", alpha=0.52, zorder=1.25)
    for lvl in (0.12, 0.26, 0.40, 0.54, 0.68, 0.82, 0.94):
        for seg in cg_t.lines(lvl):
            xc, yc = _iso_proj(seg[:, 0], seg[:, 1], np.full(len(seg), lvl), x0_r, y0_r, sx_r, sy_r, sz_r)
            ax.plot(xc, yc, color=c_vir_md, lw=0.38, ls="-", alpha=0.72, zorder=3)

    u_gh = np.linspace(-0.92, 0.85, 26)
    phi_gh = 0.5 * (1.0 - u_gh)
    for sign_g in (1.0, -1.0):
        v_edge = sign_g * 0.44
        v_mid_g = sign_g * 0.22
        z_center = (phi_gh * (0.85 + 1.15 * 0.56 ** 2)) / max(z_scale, 1e-6)
        z_mid_g = (phi_gh * (0.85 + 1.15 * (0.56 + abs(v_mid_g)) ** 2)) / max(z_scale, 1e-6)
        z_outer = (phi_gh * (0.85 + 1.15 * (0.56 + abs(v_edge)) ** 2)) / max(z_scale, 1e-6)
        xc_g, yc_g = _iso_proj(u_gh, np.zeros_like(u_gh), z_center, x0_r, y0_r, sx_r, sy_r, sz_r)
        xm_g, ym_g = _iso_proj(u_gh, np.full_like(u_gh, v_mid_g), z_mid_g, x0_r, y0_r, sx_r, sy_r, sz_r)
        xo_g, yo_g = _iso_proj(u_gh, np.full_like(u_gh, v_edge), z_outer, x0_r, y0_r, sx_r, sy_r, sz_r)
        gh_poly = np.vstack([np.column_stack([xc_g, yc_g]), np.column_stack([xo_g[::-1], yo_g[::-1]])])
        ax.add_patch(mpatches.Polygon(gh_poly, closed=True, fc=c_ter, ec="none", alpha=0.14, zorder=3.8))
        ax.plot(xm_g, ym_g, color=c_ter, lw=0.36, ls=":", alpha=0.50, zorder=3.9)
        for u_rib_idx in (6, 13, 20):
            ax.plot([float(xc_g[u_rib_idx]), float(xo_g[u_rib_idx])], [float(yc_g[u_rib_idx]), float(yo_g[u_rib_idx])], color=c_ter, lw=0.32, ls=":", alpha=0.50, zorder=3.95)
        ax.plot(xo_g, yo_g, color=c_ter, lw=0.52, ls="--", alpha=0.62, zorder=4.0)

    u_r = np.linspace(-1.0, 1.0, 50)
    phi_r = 0.5 * (1.0 - u_r)
    v_c = phi_r * (0.85 + 1.15 * 0.56 ** 2)
    z_sharp = v_c / max(z_scale, 1e-6)
    z_lse_r = -tau_lse * np.log(2.0 * np.exp(-v_c / tau_lse))
    z_lse_r = np.maximum(z_lse_r - z_lse_r[-1], 0.0) / max(z_scale, 1e-6)
    x_rs, y_rs = _iso_proj(u_r, np.zeros_like(u_r), z_sharp, x0_r, y0_r, sx_r, sy_r, sz_r)
    x_rl, y_rl = _iso_proj(u_r, np.zeros_like(u_r), z_lse_r, x0_r, y0_r, sx_r, sy_r, sz_r)
    x_rf, y_rf = _iso_proj(u_r, np.zeros_like(u_r), np.zeros_like(u_r), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.plot(x_rf, y_rf, color=c_ter, lw=0.42, ls=":", alpha=0.45, zorder=1.30)
    moll_poly = np.vstack([np.column_stack([x_rs, y_rs]), np.column_stack([x_rl[::-1], y_rl[::-1]])])
    ax.add_patch(mpatches.Polygon(moll_poly, closed=True, fc=c_vir_gl, ec="none", alpha=0.55, zorder=4.1))
    ax.plot(x_rs, y_rs, color=c_ter, lw=0.82, ls="--", zorder=4.2)
    ax.plot(x_rl, y_rl, color=c_vir, lw=1.18, ls="-", zorder=5)
    ax.plot([float(x_rs[0]), float(x_rl[0])], [float(y_rs[0]), float(y_rl[0])], color=c_vir_md, lw=0.48, ls=":", zorder=5.2)
    ax.scatter([float(x_rs[0])], [float(y_rs[0])], s=7.2, fc="#FFFFFF", ec=c_ter, lw=0.62, zorder=5.6)
    ax.scatter([float(x_rl[0])], [float(y_rl[0])], s=7.8, fc=c_vir, ec="#FFFFFF", lw=0.28, zorder=5.8)

    def _eval_zn(uu: np.ndarray, vv: np.ndarray) -> np.ndarray:
        ph = 0.5 * (1.0 - uu)
        a1 = ph * (0.85 + 1.15 * (vv + 0.56) ** 2)
        a2 = ph * (0.85 + 1.15 * (vv - 0.56) ** 2)
        zr = -tau_lse * np.log(np.exp(-a1 / tau_lse) + np.exp(-a2 / tau_lse))
        return np.maximum(zr, 0.0) / max(z_scale, 1e-6) + 0.015

    u_st = np.linspace(-0.86, 1.0, 48)
    for dv2, lw2, al2 in ((-0.10, 0.45, 0.45), (0.10, 0.45, 0.45)):
        v_p2 = 0.56 + dv2 * np.cos(0.45 * np.pi * u_st)
        xp2, yp2 = _iso_proj(u_st, v_p2, _eval_zn(u_st, v_p2), x0_r, y0_r, sx_r, sy_r, sz_r)
        ax.plot(xp2, yp2, color=c_cob, lw=lw2, ls="-", alpha=al2, zorder=4)
    v_sec = 0.55 + 0.04 * np.sin(np.pi * (u_st + 1.0) * 0.5)
    xs_2, ys_2 = _iso_proj(u_st, v_sec, _eval_zn(u_st, v_sec), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.plot(xs_2[:-2], ys_2[:-2], color=c_cob, lw=0.85, ls="-", alpha=0.82, zorder=4.5)
    ax.annotate("", xy=(float(xs_2[-1]), float(ys_2[-1])), xytext=(float(xs_2[-5]), float(ys_2[-5])), arrowprops={"arrowstyle": "-|>", "color": c_cob, "lw": 0.74, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5.5}, zorder=5)
    u_samp_b = np.linspace(-0.72, 0.78, 5)
    v_samp_b = 0.56 + np.array([0.04, -0.04, 0.03, -0.03, 0.02])
    xs_b, ys_b = _iso_proj(u_samp_b, v_samp_b, _eval_zn(u_samp_b, v_samp_b), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.scatter(xs_b, ys_b, s=6.8, fc=c_cob, ec="#FFFFFF", lw=0.25, zorder=5.8)

    for dv, lw_s, al_s in ((-0.15, 0.45, 0.35), (-0.075, 0.55, 0.54), (0.075, 0.55, 0.54), (0.15, 0.45, 0.35)):
        v_p = -0.56 + dv * np.cos(0.45 * np.pi * u_st)
        xp_s, yp_s = _iso_proj(u_st, v_p, _eval_zn(u_st, v_p), x0_r, y0_r, sx_r, sy_r, sz_r)
        ax.plot(xp_s, yp_s, color=c_vir, lw=lw_s, ls="-", alpha=al_s, zorder=4)
    v_main = -0.56 + 0.04 * np.sin(np.pi * (u_st + 1.0) * 0.5)
    xm_s, ym_s = _iso_proj(u_st, v_main, _eval_zn(u_st, v_main), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.plot(xm_s[:-2], ym_s[:-2], color=c_vir_dk, lw=1.25, ls="-", zorder=5)
    ax.annotate("", xy=(float(xm_s[-1]), float(ym_s[-1])), xytext=(float(xm_s[-5]), float(ym_s[-5])), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 1.08, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6.2}, zorder=6)

    u_samp = np.linspace(-0.78, 0.88, 9)
    v_samp = -0.56 + np.array([0.05, -0.04, 0.06, -0.05, 0.04, -0.03, 0.03, -0.02, 0.02])
    xs_c, ys_c = _iso_proj(u_samp, v_samp, _eval_zn(u_samp, v_samp), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.scatter(xs_c, ys_c, s=9.0, fc=c_vir, ec="#FFFFFF", lw=0.30, zorder=6)

    for uu_d, vv_0, vv_1 in ((-0.45, -0.16, -0.43), (-0.05, -0.16, -0.43), (0.35, -0.16, -0.43), (-0.45, 0.16, 0.43), (0.05, 0.16, 0.43), (0.35, 0.16, 0.43), (-0.28, -0.90, -0.65), (-0.28, 0.90, 0.65)):
        xd0, yd0 = _iso_proj(uu_d, vv_0, float(_eval_zn(np.array([uu_d]), np.array([vv_0]))[0]) + 0.02, x0_r, y0_r, sx_r, sy_r, sz_r)
        xd1, yd1 = _iso_proj(uu_d, vv_1, float(_eval_zn(np.array([uu_d]), np.array([vv_1]))[0]) + 0.02, x0_r, y0_r, sx_r, sy_r, sz_r)
        ax.annotate("", xy=(float(xd1), float(yd1)), xytext=(float(xd0), float(yd0)), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 0.56, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.2}, zorder=5.6)

    xv_p, yv_p = _iso_proj(-1.0, -0.58, float(_eval_zn(np.array([-1.0]), np.array([-0.58]))[0]), x0_r, y0_r, sx_r, sy_r, sz_r)
    xv_m, yv_m = _iso_proj(-1.0, 0.58, float(_eval_zn(np.array([-1.0]), np.array([0.58]))[0]), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.text(float(xv_p) - 1.45, float(yv_p) - 0.35, r"$V_+$", fontsize=4.6, fontfamily="Times New Roman", color=C_INK, ha="right", va="top", bbox={"boxstyle": "square,pad=0.06", "fc": "#FFFFFF", "ec": "none", "alpha": 0.85}, zorder=7)
    ax.text(float(xv_m) - 2.55, float(yv_m) + 1.25, r"$V_-$", fontsize=4.6, fontfamily="Times New Roman", color=C_INK, ha="right", va="bottom", bbox={"boxstyle": "square,pad=0.06", "fc": "#FFFFFF", "ec": "none", "alpha": 0.85}, zorder=7)
    x_gv, y_gv = _iso_proj(-0.45, 0.30, float(_eval_zn(np.array([-0.45]), np.array([0.30]))[0]) + 0.04, x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.text(62.4, 21.6, r"$-D_\Sigma \nabla_x V$", fontsize=4.25, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=7)
    ax.annotate("", xy=(float(x_gv), float(y_gv)), xytext=(66.4, 21.3), arrowprops={"arrowstyle": "->", "color": c_vir_dk, "lw": 0.48, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.2}, zorder=6)

    xr_t, yr_t = _iso_proj(np.ones_like(v_rim), v_rim, np.zeros_like(v_rim), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.plot(xr_t, yr_t, color=c_vir_dk, lw=1.18, ls="-", zorder=5)
    x_pin_v, y_pin_v = _iso_proj(np.array([1.0, 1.0]), np.array([-0.56, 0.56]), np.zeros(2), x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.scatter(x_pin_v, y_pin_v, s=10.5, fc="#FFFFFF", ec=c_vir_dk, lw=0.78, zorder=6.2)
    ax.scatter(x_pin_v, y_pin_v, s=2.4, fc=c_gld, ec="none", zorder=6.3)

    x_bd_r, y_bd_r = _iso_proj(1.0, 0.15, 0.0, x0_r, y0_r, sx_r, sy_r, sz_r)
    ax.text(float(x_bd_r) + 0.55, float(y_bd_r) - 0.15, r"$\partial D$" + "\n(exact BC)", fontsize=4.55, fontfamily="Times New Roman", color=C_INK, ha="left", va="top", linespacing=1.42, zorder=6)
    ax.text(80.6, 22.8, "Caustic ridge\n(Boltzmann LSE)", fontsize=4.45, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", linespacing=1.50, zorder=7)
    ax.annotate("", xy=(float(x_rl[14]), float(y_rl[14]) + 0.12), xytext=(80.2, 22.5), arrowprops={"arrowstyle": "->", "color": c_vir, "lw": 0.55, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.6}, zorder=6)
    _draw_triad(64.2, 8.6, 1.8, 1.4, 1.6, r"$V$")

    # Borderless Tufte Micro-Plot: Caustic Smoothing
    ix2, iy2, iw2, ih2 = 85.4, 19.1, 12.6, 6.7
    ax.text(ix2 + 0.5 * iw2, iy2 + ih2 - 0.35, "Caustic smoothing", fontsize=4.3, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", zorder=7)
    ax.annotate("", xy=(ix2 + 0.7, iy2 + ih2 - 1.5), xytext=(ix2 + 0.7, iy2 + 1.35), arrowprops={"arrowstyle": "-|>", "color": "#56697F", "lw": 0.48, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 3.4}, zorder=6)
    ax.annotate("", xy=(ix2 + iw2 - 0.5, iy2 + 1.35), xytext=(ix2 + 0.7, iy2 + 1.35), arrowprops={"arrowstyle": "-|>", "color": "#56697F", "lw": 0.48, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 3.4}, zorder=6)
    xs_c2 = np.linspace(-1.0, 1.0, 64)
    y_p1 = 0.22 + 0.95 * (xs_c2 + 0.56) ** 2
    y_p2 = 0.22 + 0.95 * (xs_c2 - 0.56) ** 2
    y_min_sh = np.minimum(y_p1, y_p2)
    tau_i2 = 0.12
    y_lse_i2 = -tau_i2 * np.log(np.exp(-y_p1 / tau_i2) + np.exp(-y_p2 / tau_i2))
    y_low2 = float(y_lse_i2.min())
    y_span2 = max(float(y_min_sh.max()) - y_low2, 1e-6)
    x_map2 = ix2 + 0.85 + (xs_c2 + 1.0) * 0.5 * (iw2 - 1.6)
    y_base2 = iy2 + 1.45
    y_h2 = ih2 - 3.30
    y_sh_plot = y_base2 + (y_min_sh - y_low2) / y_span2 * y_h2
    y_lse_plot = y_base2 + (y_lse_i2 - y_low2) / y_span2 * y_h2
    ax.fill_between(x_map2, y_lse_plot, y_sh_plot, fc=c_vir_gl, ec="none", alpha=0.62, zorder=6.1)
    idx_mid2 = len(x_map2) // 2
    x_mid2 = float(x_map2[idx_mid2])
    ax.plot([x_mid2, x_mid2], [y_base2, float(y_sh_plot[idx_mid2]) + 0.35], color="#8B9EB3", lw=0.44, ls=":", zorder=6.15)
    mask_g1 = (xs_c2 >= -0.02) & (xs_c2 <= 0.34)
    mask_g2 = (xs_c2 <= 0.02) & (xs_c2 >= -0.34)
    ax.plot(x_map2[mask_g1], y_base2 + np.clip((y_p1[mask_g1] - y_low2) / y_span2, 0.0, 1.20) * y_h2, color=c_ter, lw=0.45, ls=":", alpha=0.68, zorder=6.2)
    ax.plot(x_map2[mask_g2], y_base2 + np.clip((y_p2[mask_g2] - y_low2) / y_span2, 0.0, 1.20) * y_h2, color=c_ter, lw=0.45, ls=":", alpha=0.68, zorder=6.2)
    ax.plot(x_map2, y_sh_plot, color=c_ter, lw=0.85, ls="--", zorder=6.5)
    ax.plot(x_map2, y_lse_plot, color=c_vir, lw=0.98, ls="-", zorder=6.6)
    ax.scatter([x_mid2], [float(y_sh_plot[idx_mid2])], s=6.0, fc="#FFFFFF", ec=c_ter, lw=0.55, zorder=6.8)
    ax.scatter([x_mid2], [float(y_lse_plot[idx_mid2])], s=6.5, fc=c_vir, ec="#FFFFFF", lw=0.25, zorder=6.9)
    ax.text(ix2 + 0.35, iy2 + 0.15, "sharp min", fontsize=3.9, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=7)
    ax.text(ix2 + iw2 - 1.55, iy2 + 0.08, "smooth LSE", fontsize=4.4, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="bottom", zorder=7)

    ax.text(62.6, 3.35, r"Multi-sheet action manifold ($V$)", fontsize=6.0, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=7)
    ax.text(97.8, 3.35, "Prior log-PDEs stall here", fontsize=4.9, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="bottom", zorder=7)
    ax.text(62.6, 1.65, "Unscaled Log-PDE · Cheby-DeepOKAN · PirateNet · VarGrad-SOC", fontsize=4.9, fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=7)

    # =========================================================================
    # Q4 (Top-Right): Amortized High-d Operator (G_Phi) — Glass Foliation Stack
    # =========================================================================
    ax.text(62.6, 58.3, r"Amortized high-$d$ operator ($\mathcal{G}_\Phi$)", fontsize=6.0, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=8)
    ax.text(62.6, 56.5, "LD-PI-DeepONet (This work)", fontsize=4.85, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=8)
    ax.text(97.8, 56.5, "Tail & FPFT · discrete-chain IS", fontsize=4.65, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="bottom", zorder=8)

    x0_g, sx_g, sy_g = 72.2, 5.8, 3.1
    u_g = np.linspace(-1.0, 1.0, 30)
    v_g = np.linspace(-1.0, 1.0, 30)
    Ug_f, Vg_f = np.meshgrid(u_g, v_g, indexing="ij")
    y_layers = [39.8, 42.2, 44.6, 47.0, 49.4]
    sheet_fcs = ["#FFFFFF", "#F8FAFB", "#F2F6F9", "#ECF2F6", "#E5EEF4"]

    # Faint z=0 base shadow and 4 vertical dotted prism corner alignment rails
    Xc_sh, Yc_sh = _iso_proj(np.array([-1.0, 1.0, 1.0, -1.0]), np.array([-1.0, -1.0, 1.0, 1.0]), np.zeros(4), x0_g, y_layers[0] - 0.85, sx_g, sy_g, 0.0)
    ax.add_patch(mpatches.Polygon(np.column_stack([Xc_sh, Yc_sh]), closed=True, fc="#F2F2F2", ec="none", alpha=0.55, zorder=2.2))
    Xc_bot, Yc_bot = _iso_proj(np.array([-1.0, 1.0, 1.0, -1.0]), np.array([-1.0, -1.0, 1.0, 1.0]), np.zeros(4), x0_g, y_layers[0], sx_g, sy_g, 0.0)
    Xc_top, Yc_top = _iso_proj(np.array([-1.0, 1.0, 1.0, -1.0]), np.array([-1.0, -1.0, 1.0, 1.0]), np.zeros(4), x0_g, y_layers[-1], sx_g, sy_g, 0.0)
    for c_idx in range(4):
        ax.plot([float(Xc_bot[c_idx]), float(Xc_top[c_idx])], [float(Yc_bot[c_idx]), float(Yc_top[c_idx])], color="#B8C7D9", lw=0.36, ls=":", zorder=2.6)

    geo_x, geo_y = [], []
    exit_x, exit_y = [], []
    for idx_k, yk in enumerate(y_layers):
        Xc_s, Yc_s = _iso_proj(
            np.array([-1.0, 1.0, 1.0, -1.0]),
            np.array([-1.0, -1.0, 1.0, 1.0]),
            np.zeros(4),
            x0_g, yk, sx_g, sy_g, 0.0,
        )
        sheet_poly = np.column_stack([Xc_s, Yc_s])
        is_top = (idx_k == len(y_layers) - 1)
        ax.add_patch(mpatches.Polygon(
            sheet_poly, closed=True,
            fc=sheet_fcs[idx_k],
            ec=c_vir if is_top else c_vir_lt,
            lw=0.88 if is_top else 0.50,
            alpha=0.88,
            zorder=3 + idx_k,
        ))
        # Crisp geometric sheet front-edge accents (no glossy glass bevel)
        ax.plot([float(Xc_s[3]), float(Xc_s[0]), float(Xc_s[1])], [float(Yc_s[3]), float(Yc_s[0]), float(Yc_s[1])], color=c_vir_md if is_top else c_vir_lt, lw=0.90 if is_top else 0.58, ls="-", alpha=0.85, zorder=3 + idx_k + 0.1)
        ax.plot([float(Xc_s[1]), float(Xc_s[2])], [float(Yc_s[1]), float(Yc_s[2])], color=c_vir_dk if is_top else c_vir_lt, lw=1.05 if is_top else 0.62, ls="-", alpha=0.95 if is_top else 0.78, zorder=3 + idx_k + 0.25)

        shift = -0.40 + 0.20 * idx_k
        if not is_top:
            v_lo_w = max(-1.0, -shift - 0.28)
            v_hi_w = min(1.0, -shift + 0.28)
            Xw_s, Yw_s = _iso_proj(np.array([-1.0, 1.0, 1.0, -1.0]), np.array([v_lo_w, v_lo_w, v_hi_w, v_hi_w]), np.zeros(4), x0_g, yk, sx_g, sy_g, 0.0)
            ax.add_patch(mpatches.Polygon(np.column_stack([Xw_s, Yw_s]), closed=True, fc=c_vir_gl, ec="none", alpha=0.22, zorder=3 + idx_k + 0.15))

        Z_fol = 0.5 * (1.0 - Ug_f) * (0.68 + 0.60 * (Vg_f + shift) ** 2)
        z_max_top = max(float(Z_fol.max()), 1e-6)
        Z_fol_n = Z_fol / z_max_top
        sz_top = 1.45 if is_top else 0.0

        def _eval_ztop(uu: np.ndarray | float, vv: np.ndarray | float) -> np.ndarray | float:
            return (0.5 * (1.0 - uu) * (0.68 + 0.60 * (vv + shift) ** 2)) / z_max_top

        if is_top:
            xt_sk_t, yt_sk_t = _iso_proj(np.full_like(v_g, -1.0), v_g, Z_fol_n[0, :], x0_g, yk, sx_g, sy_g, sz_top)
            xt_sk_b, yt_sk_b = _iso_proj(np.full_like(v_g, -1.0), v_g, np.zeros_like(v_g), x0_g, yk, sx_g, sy_g, sz_top)
            skirt_top = np.vstack([np.column_stack([xt_sk_t, yt_sk_t]), np.column_stack([xt_sk_b[::-1], yt_sk_b[::-1]])])
            ax.add_patch(mpatches.Polygon(skirt_top, closed=True, fc="#E4ECF1", ec=c_vir_md, lw=0.35, alpha=0.55, zorder=3 + idx_k + 0.14))
            cmap_top = mcolors.LinearSegmentedColormap.from_list("q4_top", ["#F9FBFD", "#DCE7EE", "#6892AD", "#1B4F72"])
            _draw_iso_surface(ax, Ug_f, Vg_f, Z_fol_n, x0_g, yk, sx_g, sy_g, sz_top, cmap_top, 0.0, 1.0, ec=c_vir_md, lw=0.09, alpha=0.92, zorder=3 + idx_k + 0.16, wire_alpha=0.16, shade_strength=0.14, spec_strength=0.0)

        cg_f = contourpy.contour_generator(x=u_g, y=v_g, z=Z_fol.T)
        for lvl in (0.14, 0.30, 0.46, 0.62, 0.78, 0.92):
            for seg in cg_f.lines(lvl):
                z_seg = np.full(len(seg), lvl / z_max_top) if is_top else np.zeros(len(seg))
                xc, yc = _iso_proj(seg[:, 0], seg[:, 1], z_seg, x0_g, yk, sx_g, sy_g, sz_top)
                ax.plot(xc, yc, color=c_cob if is_top else "#56697F", lw=0.46 if is_top else 0.32, ls="-", alpha=0.84 if is_top else 0.52, zorder=3 + idx_k + (0.24 if is_top else 0.2))

        z_gpt = float(_eval_ztop(0.15, -shift * 0.5)) if is_top else 0.0
        xg_pt, yg_pt = _iso_proj(0.15, -shift * 0.5, z_gpt, x0_g, yk, sx_g, sy_g, sz_top)
        geo_x.append(float(xg_pt))
        geo_y.append(float(yg_pt))
        if idx_k >= 1:
            xe_pt, ye_pt = _iso_proj(1.0, -0.35 if is_top else max(min(-shift, 0.92), -0.92), 0.0, x0_g, yk, sx_g, sy_g, 0.0)
            exit_x.append(float(xe_pt))
            exit_y.append(float(ye_pt))

        if 1 <= idx_k < len(y_layers) - 1:
            ut_gh = np.linspace(-0.84, 1.0, 30)
            vt_gh = np.clip(-shift + 0.08 * np.sin(np.pi * (ut_gh + 1.0) * 0.5), -0.92, 0.92)
            xt_g, yt_g = _iso_proj(ut_gh, vt_gh, np.zeros_like(ut_gh), x0_g, yk, sx_g, sy_g, 0.0)
            ax.plot(xt_g, yt_g, color=c_vir_md, lw=0.72, ls="-", alpha=0.22 + 0.11 * idx_k, zorder=3 + idx_k + 0.30)

        if is_top:
            ut_top = np.linspace(-0.84, 1.0, 34)
            vt_top = -0.35 + 0.08 * np.sin(np.pi * (ut_top + 1.0) * 0.5)
            zt_top = _eval_ztop(ut_top, vt_top) + 0.02
            xt_p, yt_p = _iso_proj(ut_top, vt_top, zt_top, x0_g, yk, sx_g, sy_g, sz_top)
            ax.plot(xt_p[:-2], yt_p[:-2], color=c_vir_dk, lw=1.18, ls="-", zorder=3 + idx_k + 0.4)
            ax.annotate("", xy=(float(xt_p[-1]), float(yt_p[-1])), xytext=(float(xt_p[-5]), float(yt_p[-5])), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 1.08, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6.0}, zorder=3 + idx_k + 0.5)
            u_st_u = np.array([-0.44, 0.00])
            v_st_u = np.array([-0.36, -0.36])
            u_st_v = np.array([-0.22, -0.22])
            v_st_v = np.array([-0.62, -0.10])
            xs_u, ys_u = _iso_proj(u_st_u, v_st_u, _eval_ztop(u_st_u, v_st_u) + 0.03, x0_g, yk, sx_g, sy_g, sz_top)
            xs_v, ys_v = _iso_proj(u_st_v, v_st_v, _eval_ztop(u_st_v, v_st_v) + 0.03, x0_g, yk, sx_g, sy_g, sz_top)
            ax.plot(xs_u, ys_u, color=c_cob, lw=0.58, ls="-", alpha=0.84, zorder=3 + idx_k + 0.52)
            ax.plot(xs_v, ys_v, color=c_cob, lw=0.58, ls="-", alpha=0.84, zorder=3 + idx_k + 0.52)
            xc_st, yc_st = _iso_proj(-0.22, -0.36, float(_eval_ztop(-0.22, -0.36)) + 0.03, x0_g, yk, sx_g, sy_g, sz_top)
            ax.scatter([float(xc_st)], [float(yc_st)], s=6.0, fc="#FFFFFF", ec=c_cob, lw=0.58, zorder=3 + idx_k + 0.56)

    veil_poly = np.vstack([np.column_stack([geo_x[1:], geo_y[1:]]), np.column_stack([exit_x[::-1], exit_y[::-1]])])
    ax.add_patch(mpatches.Polygon(veil_poly, closed=True, fc=c_cob, ec="none", alpha=0.055, zorder=7.4))
    ax.plot(geo_x, geo_y, color=c_cob, lw=0.72, ls="--", zorder=8)
    ax.scatter(geo_x, geo_y, s=6.8, fc=c_cob, ec="#FFFFFF", lw=0.25, zorder=8.2)
    ax.plot(exit_x, exit_y, color=c_vir_md, lw=0.68, ls=":", alpha=0.80, zorder=8.1)
    ax.scatter(exit_x, exit_y, s=5.2, fc=c_vir_md, ec="#FFFFFF", lw=0.22, zorder=8.3)
    ax.text(x0_g, 35.4, r"$\psi_{\partial D}\,\mathrm{sp}(\langle \mathbf{b}(\boldsymbol{\xi}), \boldsymbol{\tau}(x,t)\rangle)$", fontsize=4.35, fontfamily="Times New Roman", color=C_INK, ha="center", va="center", zorder=8)

    x_far_rt, y_far_rt = _iso_proj(1.0, 1.0, 0.0, x0_g, y_layers[0], sx_g, sy_g, 0.0)
    dy_far_rt = float(y_far_rt) - y_layers[0]
    x_spine = float(x_far_rt) + 0.72
    ax.annotate("", xy=(x_spine, y_layers[3] - 0.25), xytext=(x_spine, y_layers[0] - 0.10), arrowprops={"arrowstyle": "-|>", "color": c_cob, "lw": 0.90, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6.0}, zorder=8)
    for y_sp_k in y_layers[:3]:
        ax.plot([float(x_far_rt) + 0.10, x_spine - 0.10], [y_sp_k + dy_far_rt, y_sp_k + dy_far_rt], color=c_cob, lw=0.45, ls=":", alpha=0.65, zorder=8.1)
    ax.scatter([x_spine] * 3, [y_sp_k + dy_far_rt for y_sp_k in y_layers[:3]], s=5.5, fc=c_cob, ec="#FFFFFF", lw=0.22, zorder=8.5)
    ax.text(x_spine + 0.42, y_layers[2] + 0.55, r"$\boldsymbol{\xi}$", fontsize=4.5, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=8)
    ax.text(x_spine + 0.42, 42.35, "Parametric\nfamily", fontsize=4.3, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="center", linespacing=1.45, zorder=8)

    y_top_tip = y_layers[-1]
    x_fork = float(x_far_rt) + 0.22
    y_fork = y_top_tip + dy_far_rt
    ax.annotate("", xy=(84.4, y_top_tip + 2.4), xytext=(x_fork, y_fork), arrowprops={"arrowstyle": "-|>", "color": C_INK, "lw": 0.62, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5.0}, zorder=8.5)
    ax.annotate("", xy=(84.4, y_top_tip - 2.1), xytext=(x_fork, y_fork), arrowprops={"arrowstyle": "-|>", "color": C_INK, "lw": 0.62, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 5.0}, zorder=8.5)
    ax.scatter([x_fork], [y_fork], s=10.5, fc="#FFFFFF", ec=c_vir, lw=0.82, zorder=9.0)
    ax.scatter([x_fork], [y_fork], s=2.8, fc=c_gld, ec="none", zorder=9.1)
    ax.text(84.7, y_top_tip + 2.4, "Mode A:\ntail & FPFT", fontsize=4.4, fontfamily="Times New Roman", color=C_INK, ha="left", va="center", linespacing=1.50, zorder=9)
    ax.text(84.7, y_top_tip - 2.1, "Mode B:\nGirsanov IS", fontsize=4.4, fontfamily="Times New Roman", color=C_INK, ha="left", va="center", linespacing=1.50, zorder=9)

    gx_a, gy_a, gw_a, gh_a = 91.6, y_top_tip + 1.35, 5.8, 2.45
    ax.annotate("", xy=(gx_a, gy_a + gh_a), xytext=(gx_a, gy_a), arrowprops={"arrowstyle": "-|>", "color": "#56697F", "lw": 0.48, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 3.4}, zorder=8.5)
    ax.annotate("", xy=(gx_a + gw_a, gy_a), xytext=(gx_a, gy_a), arrowprops={"arrowstyle": "-|>", "color": "#56697F", "lw": 0.48, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 3.4}, zorder=8.5)
    ts_fp = np.linspace(0.0, 1.0, 48)
    pdf_fp = (ts_fp ** 1.6) * np.exp(-3.8 * ts_fp)
    pdf_fp = pdf_fp / max(float(pdf_fp.max()), 1e-6)
    xf_g = gx_a + ts_fp * (gw_a - 0.2)
    yf_g = gy_a + pdf_fp * (gh_a - 0.25)
    mask_tail = ts_fp >= 0.62
    ax.fill_between(xf_g, gy_a, yf_g, fc="#F2F2F2", ec="none", alpha=0.85, zorder=8.2)
    ax.fill_between(xf_g[mask_tail], gy_a, yf_g[mask_tail], fc=c_vir_lt, ec="none", alpha=0.42, zorder=8.4)
    idx_tl = int(np.argmax(mask_tail))
    ax.plot([float(xf_g[idx_tl]), float(xf_g[idx_tl])], [gy_a, float(yf_g[idx_tl])], color=c_ter, lw=0.52, ls="--", alpha=0.82, zorder=8.7)
    ax.plot(xf_g, yf_g, color=c_vir_dk, lw=0.84, ls="-", zorder=8.8)
    idx_pk = int(np.argmax(pdf_fp))
    ax.plot([float(xf_g[idx_pk]), float(xf_g[idx_pk])], [gy_a, float(yf_g[idx_pk])], color=c_vir_dk, lw=0.40, ls=":", zorder=8.6)
    ax.scatter([float(xf_g[idx_pk])], [float(yf_g[idx_pk])], s=5.5, fc=c_vir_dk, ec="#FFFFFF", lw=0.22, zorder=9)
    ax.text(gx_a + gw_a + 0.20, gy_a, r"$t$", fontsize=3.75, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=9)
    ax.text(gx_a + 0.58 * gw_a, gy_a + gh_a + 0.15, r"$f_{\tau_D}(t)$", fontsize=4.2, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=9)

    gx_b, gy_b, gw_b = 91.6, y_top_tip - 2.75, 5.8
    vr_poly = np.array([
        [gx_b + 0.15, gy_b + 1.50],
        [gx_b + gw_b - 0.15, gy_b + 1.50],
        [gx_b + 0.66 * gw_b, gy_b + 0.48],
        [gx_b + 0.34 * gw_b, gy_b + 0.48],
    ])
    ax.add_patch(mpatches.Polygon(vr_poly, closed=True, fc=c_vir_gl, ec="none", alpha=0.45, zorder=8.1))
    ax.plot([gx_b + 0.15, gx_b + 0.34 * gw_b], [gy_b + 1.50, gy_b + 0.48], color=c_vir_lt, lw=0.42, ls=":", alpha=0.82, zorder=8.2)
    ax.plot([gx_b + gw_b - 0.15, gx_b + 0.66 * gw_b], [gy_b + 1.50, gy_b + 0.48], color=c_vir_lt, lw=0.42, ls=":", alpha=0.82, zorder=8.2)
    ax.plot([gx_b + 0.15, gx_b + gw_b - 0.15], [gy_b + 1.50, gy_b + 1.50], color="#8B9EB3", lw=0.68, ls="-", zorder=8.5)
    ax.plot([gx_b + 0.15, gx_b + 0.15], [gy_b + 1.28, gy_b + 1.72], color="#8B9EB3", lw=0.58, ls="-", zorder=8.5)
    ax.plot([gx_b + gw_b - 0.15, gx_b + gw_b - 0.15], [gy_b + 1.28, gy_b + 1.72], color="#8B9EB3", lw=0.58, ls="-", zorder=8.5)
    ax.scatter([gx_b + 0.5 * gw_b], [gy_b + 1.50], s=6.0, fc="#FFFFFF", ec="#56697F", lw=0.58, zorder=9)
    ax.plot([gx_b + 0.34 * gw_b, gx_b + 0.66 * gw_b], [gy_b + 0.48, gy_b + 0.48], color=c_vir, lw=1.15, ls="-", zorder=8.6)
    ax.plot([gx_b + 0.34 * gw_b, gx_b + 0.34 * gw_b], [gy_b + 0.26, gy_b + 0.70], color=c_vir, lw=0.88, ls="-", zorder=8.6)
    ax.plot([gx_b + 0.66 * gw_b, gx_b + 0.66 * gw_b], [gy_b + 0.26, gy_b + 0.70], color=c_vir, lw=0.88, ls="-", zorder=8.6)
    ax.scatter([gx_b + 0.5 * gw_b], [gy_b + 0.48], s=7.8, fc=c_vir, ec="#FFFFFF", lw=0.25, zorder=9.2)
    ax.plot([gx_b + 0.5 * gw_b, gx_b + 0.5 * gw_b], [gy_b + 0.48, gy_b + 1.50], color="#8B9EB3", lw=0.45, ls=":", zorder=8.3)
    ax.text(gx_b + 0.15, gy_b + 1.82, "MC", fontsize=3.65, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="bottom", zorder=9)
    ax.text(gx_b + 0.28 * gw_b, gy_b + 0.48, "IS", fontsize=3.65, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="center", zorder=9)
    ax.text(gx_b + 0.5 * gw_b, gy_b - 0.12, "discrete-chain IS", fontsize=4.15, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", zorder=9)

    # Borderless Branch-Trunk Conditioning Diagram (Zero-Shot Query)
    ix4, iy4, iw4, ih4 = 83.2, 35.2, 14.6, 6.0
    ax.text(ix4, iy4 + ih4 - 1.3, r"$\boldsymbol{\xi} \rightarrow \mathrm{Branch}$", fontsize=3.95, fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=7)
    ax.text(ix4, iy4 + ih4 - 3.0, r"$(x,t) \rightarrow \mathrm{Trunk}$", fontsize=3.95, fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=7)
    cx_o, cy_o = 94.35, iy4 + ih4 - 2.15
    ax.add_patch(mpatches.Circle((cx_o, cy_o), radius=0.95, fc="#FFFFFF", ec=c_vir, lw=0.72, zorder=6))
    ax.annotate("", xy=(cx_o - 0.98, cy_o + 0.22), xytext=(91.4, iy4 + ih4 - 1.3), arrowprops={"arrowstyle": "->", "color": c_cob, "lw": 0.48, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 3.8}, zorder=6.5)
    ax.annotate("", xy=(cx_o - 0.98, cy_o - 0.22), xytext=(91.4, iy4 + ih4 - 3.0), arrowprops={"arrowstyle": "->", "color": c_vir, "lw": 0.48, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 3.8}, zorder=6.5)
    ax.scatter([91.4], [iy4 + ih4 - 1.3], s=4.8, fc="#FFFFFF", ec=c_cob, lw=0.55, zorder=6.8)
    ax.scatter([91.4], [iy4 + ih4 - 3.0], s=4.8, fc="#FFFFFF", ec=c_vir, lw=0.55, zorder=6.8)
    ax.annotate("", xy=(cx_o + 1.98, cy_o), xytext=(cx_o + 0.98, cy_o), arrowprops={"arrowstyle": "->", "color": c_vir, "lw": 0.55, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.0}, zorder=6.5)
    ax.text(cx_o + 2.10, cy_o, r"$\hat{V}_\Phi$", fontsize=4.15, fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=7)
    ax.annotate("", xy=(95.4, 44.8), xytext=(96.85, 40.35), arrowprops={"arrowstyle": "-|>", "color": c_vir, "lw": 0.52, "ls": ":", "alpha": 0.72, "connectionstyle": "arc3,rad=0.16", "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.0}, zorder=6.8)
    ax.text(cx_o, cy_o, r"$\otimes$", fontsize=5.1, fontfamily="Times New Roman", color=C_INK, ha="center", va="center", zorder=7)
    ax.text(ix4 + 0.52 * iw4, iy4 + 0.55, "Zero-shot query", fontsize=4.15, fontweight="bold", style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=7)

    # =========================================================================
    # Central Cross-Corridors & 12-Tick Watch-Movement Medallion
    # =========================================================================
    ax.annotate("", xy=(6.2, 27.4), xytext=(6.2, 33.8), arrowprops={"arrowstyle": "-|>", "color": c_grp, "lw": 1.00, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7.2}, zorder=6)
    ax.scatter([6.2], [33.8], s=8.5, fc="#FFFFFF", ec=c_grp, lw=0.75, zorder=6.5)
    _draw_fracture(6.2, 30.6)
    ax.plot([3.10, 3.10], [28.35, 33.25], color="#B8C7D9", lw=0.42, ls="-", zorder=5.4)
    fk_bars = (
        (33.0, 1.85, 0.76, c_ter),
        (31.9, 0.96, 0.68, "#B96C50"),
        (30.8, 0.48, 0.60, "#8D7F7B"),
        (29.7, 0.24, 0.52, "#6D7B8C"),
        (28.6, 0.12, 0.44, "#94A3B4"),
    )
    for y_eb, w_eb, al_eb, col_eb in fk_bars:
        ax.plot([3.10, 3.10 + w_eb], [y_eb, y_eb], color=col_eb, lw=0.85, ls="-", alpha=al_eb, zorder=5.6)
    y_env = np.linspace(28.6, 33.0, 28)
    x_env = 3.10 + 1.85 * np.exp(-2.73 * (33.0 - y_env) / 4.4)
    ax.plot(x_env, y_env, color=c_ter, lw=0.40, ls=":", alpha=0.55, zorder=5.5)
    ax.text(8.0, 32.0, "Feynman–Kac / BKE  " + r"($\partial_t P_f = \mathcal{L} P_f$, $P_f = \mathbb{P}_x(\tau_D \leq t)$)", fontsize=4.75, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=7)
    ax.text(8.0, 29.2, "Linear expectation: exponential tail & gradient collapse", fontsize=4.65, style="italic", fontfamily="Times New Roman", color=C_INK, ha="left", va="center", zorder=7)

    ax.annotate("", xy=(93.8, 33.8), xytext=(93.8, 27.4), arrowprops={"arrowstyle": "-|>", "color": c_vir, "lw": 1.24, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7.5}, zorder=6)
    for y_cv in (29.4, 31.6):
        ax.annotate("", xy=(93.8, y_cv + 0.35), xytext=(93.8, y_cv - 0.35), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 0.72, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.5}, zorder=6.2)
    ax.scatter([93.8], [27.4], s=10.0, fc="#FFFFFF", ec=c_vir, lw=0.88, zorder=6.5)

    def _micro_sheet(xc_m: float, yc_m: float, fc_m: str, ec_m: str, lw_m: float, z_m: float) -> None:
        pts_m = np.array([[xc_m - 0.80, yc_m - 0.18], [xc_m + 0.50, yc_m - 0.32], [xc_m + 0.80, yc_m + 0.18], [xc_m - 0.50, yc_m + 0.32]])
        ax.add_patch(mpatches.Polygon(pts_m, closed=True, fc=fc_m, ec=ec_m, lw=lw_m, alpha=0.86, zorder=z_m))

    ax.plot([95.65, 95.45], [28.65, 31.45], color=c_vir_lt, lw=0.38, ls=":", alpha=0.72, zorder=5.3)
    ax.plot([96.75, 96.95], [28.65, 31.45], color=c_vir_lt, lw=0.38, ls=":", alpha=0.72, zorder=5.3)
    _micro_sheet(96.20, 28.45, "#F4F7FA", c_vir, 0.48, 5.5)
    _micro_sheet(96.20, 31.55, "#FFFFFF", c_vir_lt, 0.42, 5.6)
    _micro_sheet(96.20, 32.25, "#F4F7FA", c_vir, 0.46, 5.7)
    _micro_sheet(96.20, 32.95, "#E4ECF1", c_vir_dk, 0.58, 5.8)
    ax.text(92.0, 32.0, "Operator amortization  " + r"($\hat{V}_\Phi(x,t;\boldsymbol{\xi})$, $\mathrm{tr}(D_\Sigma \mathrm{Hess}_x V)$)", fontsize=4.75, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="right", va="center", zorder=7)
    ax.text(92.0, 29.2, r"Multi-head DeepONet + split STDE ($d$-free trace)", fontsize=4.65, style="italic", fontfamily="Times New Roman", color=C_INK, ha="right", va="center", zorder=7)

    s_dg = np.linspace(0.05, 0.93, 44)
    x_dg = 60.6 - 21.2 * s_dg
    y_dg = 51.4 + 1.48 * 4.0 * s_dg * (1.0 - s_dg)
    w_dg = 0.28 + 0.42 * np.sin(np.pi * s_dg)
    ax.fill_between(x_dg, y_dg - w_dg, y_dg + w_dg, fc=c_vir_gl, ec="none", alpha=0.22, zorder=5.1)
    ax.plot(x_dg, y_dg + w_dg, color=c_vir_lt, lw=0.35, ls="-", alpha=0.45, zorder=5.2)
    ax.plot(x_dg, y_dg - w_dg, color=c_vir_lt, lw=0.35, ls="-", alpha=0.45, zorder=5.2)
    s_arc_dg = np.linspace(-1.0, 1.0, 13)
    for idx_wf in (10, 22, 34):
        dx_t = float(x_dg[idx_wf + 1] - x_dg[idx_wf - 1])
        dy_t = float(y_dg[idx_wf + 1] - y_dg[idx_wf - 1])
        nm_t = math.hypot(dx_t, dy_t) + 1e-9
        tx_t, ty_t = dx_t / nm_t, dy_t / nm_t
        nx_t, ny_t = -ty_t, tx_t
        hw_t = 0.85 * float(w_dg[idx_wf])
        xw_t = float(x_dg[idx_wf]) + s_arc_dg * hw_t * nx_t + 0.14 * (1.0 - s_arc_dg ** 2) * tx_t
        yw_t = float(y_dg[idx_wf]) + s_arc_dg * hw_t * ny_t + 0.14 * (1.0 - s_arc_dg ** 2) * ty_t
        ax.plot(xw_t, yw_t, color=c_vir_md, lw=0.40, ls="-", alpha=0.45, zorder=5.3)
    ax.annotate("", xy=(39.4, 51.4), xytext=(60.6, 51.4), arrowprops={"arrowstyle": "-|>", "color": c_vir, "lw": 1.22, "connectionstyle": "arc3,rad=0.14", "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7.2}, zorder=6)
    for idx_cv in (14, 29):
        ax.annotate("", xy=(float(x_dg[idx_cv + 1]), float(y_dg[idx_cv + 1])), xytext=(float(x_dg[idx_cv - 1]), float(y_dg[idx_cv - 1])), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 0.72, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.5}, zorder=6.2)
    ax.scatter([60.6], [51.4], s=10.0, fc="#FFFFFF", ec=c_vir, lw=0.88, zorder=6.5)
    ax.text(50.0, 58.55, "Doob–Girsanov control", fontsize=5.05, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=7)
    ax.text(50.0, 56.35, r"$\tilde{f} = f - D_\Sigma \nabla_x \hat{V}_\Phi$", fontsize=4.8, fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=7)
    ax.text(50.0, 54.35, "Active tube & Girsanov IS", fontsize=4.65, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=7)

    ax.annotate("", xy=(60.6, 46.2), xytext=(39.4, 46.2), arrowprops={"arrowstyle": "-|>", "color": c_grp, "lw": 0.88, "ls": "--", "connectionstyle": "arc3,rad=0.14", "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6.6}, zorder=5)
    ax.scatter([39.4], [46.2], s=8.5, fc="#FFFFFF", ec=c_grp, lw=0.75, zorder=6.5)
    _draw_fracture(50.0, 44.6)
    ax.text(50.0, 43.2, r"Prior MC / single-query SOC" + "\n" + r"fractures (no $\boldsymbol{\xi}$ amortization)", fontsize=4.6, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", linespacing=1.34, zorder=7)

    ax.annotate("", xy=(60.6, 13.6), xytext=(39.4, 13.6), arrowprops={"arrowstyle": "-|>", "color": c_vir, "lw": 1.24, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7.5}, zorder=6)
    for x_cv in (46.6, 53.4):
        ax.annotate("", xy=(x_cv + 0.45, 13.6), xytext=(x_cv - 0.45, 13.6), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 0.72, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.5}, zorder=6.2)
    ax.scatter([39.4], [13.6], s=10.0, fc="#FFFFFF", ec=c_vir, lw=0.88, zorder=6.5)
    cmap_ch = mcolors.LinearSegmentedColormap.from_list("ch_grad", [c_ter, c_gld, c_vir])
    s_ch_up = (0.04, 0.09, 0.17, 0.28, 0.43, 0.65, 0.94)
    s_ch_lo = np.linspace(0.06, 0.94, 7)
    for s_up, s_lo in zip(s_ch_up, s_ch_lo):
        x_up = 41.0 + 17.8 * s_up
        x_lo = 41.0 + 17.8 * float(s_lo)
        ax.plot([x_up, x_lo], [13.42, 12.96], color=cmap_ch(s_up), lw=0.52, ls="-", alpha=0.80, zorder=5.8)
    ax.text(50.0, 17.2, "Inverse Cole–Hopf lift", fontsize=5.05, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=7)
    ax.text(50.0, 15.0, r"$V = -\varepsilon \log P_f$", fontsize=4.85, fontfamily="Times New Roman", color=C_INK, ha="center", va="bottom", zorder=7)
    ax.text(50.0, 12.1, r"$\partial_t V = \mathcal{L} V - \tfrac{1}{2}\langle \nabla_x V, D_\Sigma \nabla_x V\rangle$", fontsize=4.45, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", zorder=7)
    ax.text(50.0, 9.6, "Exact BC · Boltzmann LSE\nrestores basin gradients", fontsize=4.45, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="top", linespacing=1.50, zorder=7)

    # Clean Geometric Commutative Diagram Centerpiece (minimal single-ring cycle, zero dial ornaments)
    cx_s, cy_s = 50.0, 30.6
    ax.add_patch(mpatches.Circle((cx_s, cy_s), radius=8.9, fc="#FFFFFF", ec="none", zorder=3.0))
    compass_specs = [
        (135.0, r"$\Omega$"),
        (225.0, r"$P_f$"),
        (315.0, r"$V$"),
        (45.0, r"$\mathcal{G}_\Phi$"),
    ]
    for ang_s, clbl in compass_specs:
        as_r = math.radians(ang_s)
        ax.text(cx_s + 10.6 * math.cos(as_r), cy_s + 10.6 * math.sin(as_r), clbl, fontsize=4.6, fontfamily="Times New Roman", color=C_INK, ha="center", va="center", zorder=6)

    th_act = np.radians(np.linspace(225.0, 495.0, 108))
    th_frac = np.radians(np.linspace(135.0, 225.0, 36))
    ax.plot(cx_s + 7.5 * np.cos(th_act), cy_s + 7.5 * np.sin(th_act), color=c_vir, lw=0.85, ls="-", zorder=4)
    ax.plot(cx_s + 7.5 * np.cos(th_frac), cy_s + 7.5 * np.sin(th_frac), color=c_grp, lw=0.72, ls="--", alpha=0.75, zorder=4)
    for ang_d in (0.0, 90.0, 180.0, 270.0):
        ar = math.radians(ang_d)
        px_r, py_r = cx_s + 7.5 * math.cos(ar), cy_s + 7.5 * math.sin(ar)
        if ang_d == 180.0:
            ax.scatter([px_r], [py_r], s=7.5, fc="#FFFFFF", ec="none", zorder=6.0)
            for sgn_f in (-1.0, 1.0):
                ax.plot([px_r - 0.20 + sgn_f * 0.11, px_r + 0.20 + sgn_f * 0.11], [py_r - 0.16, py_r + 0.16], color=c_ter, lw=0.75, ls="-", zorder=6.1)
        else:
            tx_c, ty_c = -math.sin(ar), math.cos(ar)
            ax.annotate("", xy=(px_r + 0.22 * tx_c, py_r + 0.22 * ty_c), xytext=(px_r - 0.22 * tx_c, py_r - 0.22 * ty_c), arrowprops={"arrowstyle": "-|>", "color": c_vir_dk, "lw": 0.72, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4.2}, zorder=6)
    ax.text(cx_s, cy_s + 2.35, "LD-PI-DeepONet", fontsize=5.35, fontweight="bold", fontfamily="Times New Roman", color=C_INK, ha="center", va="center", zorder=7)
    ax.text(cx_s, cy_s + 0.25, "Coupled operator\n& IS feedback", fontsize=4.5, style="italic", fontfamily="Times New Roman", color=C_INK, ha="center", va="center", linespacing=1.28, zorder=7)
    ax.plot([cx_s - 3.55, cx_s + 3.55], [cy_s - 1.32, cy_s - 1.32], color="#B8BFC6", lw=0.42, ls="-", zorder=6.2)
    ax.text(cx_s, cy_s - 2.22, r"$\Omega\!\leftrightarrow\!P_f\!\leftrightarrow\!V\!\leftrightarrow\!\mathcal{G}_\Phi$", fontsize=4.35, fontfamily="Times New Roman", color=C_INK, ha="center", va="center", zorder=7)

    # Collect TikZ overlay + render text-free vector art layer
    tex_dir = results_dir / "tex_preview"
    tex_dir.mkdir(parents=True, exist_ok=True)
    art_pdf = tex_dir / "fig_pos_art.pdf"
    fig.savefig(art_pdf, format="pdf", facecolor="white")
    plt.close(fig)

    nodes_tex = "\n".join(tikz_nodes)
    tex_src = _tikz_preamble(h_cm) + rf"""
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\useasboundingbox (0,0) rectangle (16.51cm,{h_cm:.4f}cm);
\node[anchor=south west,inner sep=0pt] at (0cm,0cm) {{\includegraphics[width=16.51cm,height={h_cm:.4f}cm]{{fig_pos_art.pdf}}}};
{nodes_tex}
\end{{tikzpicture}}
\end{{document}}
"""
    pdf_path, png_path = _compile_tikz_figure(tex_src, "fig_positioning_landscape", results_dir, out_dir)
    print(f"Saved Positioning Figure: {pdf_path} and {png_path}")


def _compile_tikz_figure(
    tex_src: str,
    stem: str,
    results_dir: Path,
    out_dir: Path,
) -> tuple[Path, Path]:
    """Compile a native LaTeX TikZ/PGFPlots figure at exact 6.50 in width and render 300 dpi PNG."""
    import os
    import shutil
    import subprocess
    import fitz

    tex_dir = results_dir / "tex_preview"
    tex_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_path = tex_dir / f"{stem}.tex"
    tex_path.write_text(tex_src, encoding="utf-8")

    pdflatex_bin = shutil.which("pdflatex")
    if pdflatex_bin is None:
        candidate = Path(r"D:\texlive\2026\bin\windows\pdflatex.exe")
        if candidate.exists():
            pdflatex_bin = str(candidate)
    if pdflatex_bin is None:
        raise RuntimeError("pdflatex executable not found on PATH or D:\\texlive\\2026\\bin\\windows")

    env = dict(os.environ)
    tex_bin = str(Path(pdflatex_bin).parent)
    if tex_bin not in env.get("PATH", ""):
        env["PATH"] = f"{tex_bin};{env.get('PATH', '')}"

    res = subprocess.run(
        [pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
        cwd=str(tex_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"pdflatex failed on {tex_path}:\n{res.stdout[-2500:]}\n{res.stderr[-1000:]}")

    compiled_pdf = tex_dir / f"{stem}.pdf"
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    shutil.copy2(compiled_pdf, pdf_path)

    doc = fitz.open(str(pdf_path))
    try:
        pg = doc[0]
        rect = pg.rect
        if abs(float(rect.width) - 468.0) > 1.5:
            raise RuntimeError(f"Expected 468.0 pt (6.50 in) width for {pdf_path}, got {rect.width:.2f} pt")
        bad_t3 = [f for f in pg.get_fonts() if "Type3" in str(f[2]) or "type3" in str(f[3]).lower()]
        if bad_t3:
            raise RuntimeError(f"Disallowed Type3 fonts in {pdf_path}: {bad_t3}")
        mat = fitz.Matrix(300.0 / 72.0, 300.0 / 72.0)
        pix = pg.get_pixmap(matrix=mat, alpha=False)
        pix.save(str(png_path))
    finally:
        doc.close()

    return pdf_path, png_path


def _tikz_math_size_floor() -> str:
    """Enforce >= 5.20 pt math script/scriptscript sizes across all TikZ font sizes."""
    ds_specs = [
        ("5.2", "5.2", "5.2"), ("5.3", "5.2", "5.2"), ("5.4", "5.2", "5.2"),
        ("5.5", "5.2", "5.2"), ("5.6", "5.2", "5.2"), ("5.65", "5.2", "5.2"), ("5.7", "5.2", "5.2"),
        ("5.8", "5.2", "5.2"), ("5.9", "5.2", "5.2"), ("6.0", "5.3", "5.2"),
        ("6.1", "5.3", "5.2"), ("6.2", "5.3", "5.2"), ("6.3", "5.3", "5.2"),
        ("6.4", "5.4", "5.2"), ("6.5", "5.4", "5.2"), ("6.6", "5.4", "5.2"),
        ("6.7", "5.4", "5.2"), ("6.8", "5.5", "5.2"), ("6.9", "5.5", "5.2"),
        ("7.0", "5.5", "5.2"), ("7.1", "5.6", "5.2"), ("7.2", "5.6", "5.2"),
        ("7.3", "5.6", "5.2"), ("7.4", "5.6", "5.2"), ("7.5", "5.7", "5.2"),
        ("7.6", "5.7", "5.2"), ("7.8", "5.7", "5.2"), ("8.0", "6.0", "5.3"),
        ("8.1", "6.0", "5.3"), ("8.2", "6.0", "5.3"), ("8.4", "6.0", "5.3"),
        ("8.5", "6.0", "5.3"), ("8.8", "6.4", "5.5"), ("8.9", "6.4", "5.5"),
        ("9.0", "6.4", "5.5"), ("9.2", "6.4", "5.5"), ("9.5", "6.6", "5.6"),
        ("10.0", "7.0", "5.8"),
    ]
    decls = "\n  ".join(f"\\DeclareMathSizes{{{d}}}{{{d}}}{{{s}}}{{{ss}}}%" for d, s, ss in ds_specs)
    return "\\makeatletter\n\\AtBeginDocument{%\n  " + decls + "\n}\n\\makeatother\n"


def _tikz_preamble(height_cm: float) -> str:
    """Return consistent Times+newtxmath TikZ/PGFPlots preamble with main.tex grammar + scientific palette."""
    math_floor = _tikz_math_size_floor()
    return rf"""\documentclass{{article}}
\usepackage[paperwidth=16.51cm,paperheight={height_cm:.2f}cm,margin=0pt]{{geometry}}
\usepackage[utf8]{{inputenc}}
\usepackage{{times}}
\usepackage{{mathtools}}
\usepackage{{newtxmath}}
\usepackage{{bm}}
\usepackage{{xcolor}}
\usepackage{{tikz}}
\usepackage{{pgfplots}}
\usetikzlibrary{{arrows.meta,positioning,calc,patterns,plotmarks}}
\pgfplotsset{{compat=1.18}}
\pagestyle{{empty}}
\setlength{{\parindent}}{{0pt}}
{math_floor}
\definecolor{{mblue}}{{HTML}}{{4A6572}}
\definecolor{{morange}}{{HTML}}{{8C3B2B}}
\definecolor{{mteal}}{{HTML}}{{1B4F72}}
\definecolor{{mgrey}}{{HTML}}{{666666}}
\definecolor{{mcaption}}{{HTML}}{{444444}}
\definecolor{{mamber}}{{HTML}}{{444444}}
\definecolor{{mgrid}}{{HTML}}{{E8EAEC}}

\tikzset{{
  every picture/.style={{font=\fontsize{{8.1}}{{9.8}}\selectfont,>=Latex}},
  every node/.style={{font=\fontsize{{8.1}}{{9.8}}\selectfont,inner sep=1.4pt}},
  head/.style={{font=\fontsize{{9.0}}{{10.8}}\selectfont\bfseries,anchor=west}},
  tinytext/.style={{font=\fontsize{{6.9}}{{8.4}}\selectfont}},
  eq/.style={{font=\fontsize{{7.3}}{{8.9}}\selectfont,align=center}},
  wire/.style={{draw=black,line width=.52pt}},
  arr/.style={{->,black,line width=.65pt}},
  mathaxis/.style={{->,black,line width=.54pt}},
  fwbox/.style={{draw=black,line width=.54pt,fill=white,align=center,font=\fontsize{{7.2}}{{9.6}}\selectfont,inner xsep=1.8mm,inner ysep=1.2mm}},
}}
\pgfplotsset{{
  mresult/.style={{
    scale only axis,anchor=south west,axis lines*=left,
    axis line style={{black,line width=.58pt}},
    tick align=outside,tick style={{black,line width=.50pt}},
    major tick length=2.2pt,minor tick num=0,scaled ticks=false,
    tick label style={{font=\fontsize{{7.0}}{{8.4}}\selectfont}},
    label style={{font=\fontsize{{7.6}}{{9.0}}\selectfont}},
    ymajorgrids=true,xmajorgrids=false,
    grid style={{mgrid,line width=.38pt}},
    unbounded coords=jump,clip=true,
  }}
}}
"""


# ---------------------------------------------------------------------------
# Figure 4: Mechanism 1 - Cole-Hopf Rescue, IG-IC Regularization & Theorem 1
# ---------------------------------------------------------------------------
def generate_mechanism_cole_hopf_ic(results_dir: Path, out_dir: Path) -> None:
    """Generate native LaTeX TikZ/PGFPlots Mechanism 1 figure (exact 6.50 in width)."""
    m1_data = np.load(results_dir / "milestone1_plot_data.npz")
    x_prof = m1_data["vprof_x"]
    v_exact = m1_data["vprof_v_exact"][3]
    eps_ref = float(m1_data["conv_xi"][2])
    pf_exact = np.exp(-np.clip(v_exact, 0.0, 40.0) / max(eps_ref, 1e-6))

    dv_dx = np.abs(np.gradient(v_exact, x_prof))
    dp_dx = np.abs(np.gradient(pf_exact, x_prof))
    mask_a = (x_prof >= -1.52) & (x_prof <= 0.0)
    idx_cand = np.where(mask_a)[0]
    pick_idx = sorted(set(idx_cand[::3].tolist()) | {int(idx_cand[0]), int(idx_cand[-1])})
    x_sub = x_prof[pick_idx]
    dv_sub = np.clip(dv_dx[pick_idx], 3e-7, 20.0)
    dp_sub = np.clip(dp_dx[pick_idx], 3e-7, 20.0)

    def _coords(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(xs, ys))

    coords_dv = _coords(x_sub, dv_sub)
    coords_dp = _coords(x_sub, dp_sub)

    # Closed basin gradient-gap ribbon on [-1.20, -0.60] matching (b-right) erfc ribbon
    dv_clip = np.clip(dv_dx, 3e-7, 20.0)
    dp_clip = np.clip(dp_dx, 3e-7, 20.0)
    x_rib = np.concatenate(([-1.20], x_sub[(x_sub > -1.20) & (x_sub < -0.60)], [-0.60]))
    dv_rib = np.interp(x_rib, x_prof, dv_clip)
    dp_rib = np.interp(x_rib, x_prof, dp_clip)
    rib_pts = [f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(x_rib, dv_rib)] + [
        f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(x_rib[::-1], dp_rib[::-1])
    ]
    coords_grad_ribbon = " ".join(rib_pts)

    # Place caliper at left of [-1.2,-0.6] so anchor=west badge stays inside basin band
    x_cal = -1.14
    idx_cal = int(np.argmin(np.abs(x_prof - x_cal)))
    x_cal_actual = float(x_prof[idx_cal])
    dv_cal = float(dv_dx[idx_cal])
    dp_cal = max(float(dp_dx[idx_cal]), 5e-7)
    y_cal_mid = math.sqrt(dv_cal * dp_cal)

    # Analytical curves for Panel a-left so tangent-slope triangle sits cleanly on V(x)
    s_grid = np.linspace(0.0, 1.0, 49)
    x_al = 0.62 + 2.62 * s_grid
    v_al = 9.22 + 2.48 * (1.0 - s_grid ** 1.75)
    pf_al = 9.24 + 2.52 * np.exp(-9.0 * (1.0 - s_grid))
    coords_al_v = _coords(x_al, v_al)
    coords_al_p = _coords(x_al, pf_al)

    # Exact tangent triangle on V(x) between s=0.36 and s=0.54 (well left of steep P_f rise)
    s1_tri, s2_tri = 0.36, 0.54
    xt1 = 0.62 + 2.62 * s1_tri
    yt1 = 9.22 + 2.48 * (1.0 - s1_tri ** 1.75)
    xt2 = 0.62 + 2.62 * s2_tri
    yt2 = 9.22 + 2.48 * (1.0 - s2_tri ** 1.75)
    dx_tri, dy_tri = xt2 - xt1, yt2 - yt1

    # Exact Cole-Hopf lift endpoints at x = 1.10 (open P_f dot -> filled V dot)
    x_lift = 1.10
    s_lift = (x_lift - 0.62) / 2.62
    y_v_lift = 9.22 + 2.48 * (1.0 - s_lift ** 1.75)
    y_pf_lift = 9.24 + 2.52 * math.exp(-9.0 * (1.0 - s_lift))

    # Analytical IG-IC curves vs Varadhan action (Panel b)
    z_grid = np.linspace(0.02, 5.80, 95)
    vn_norm = -0.25  # v_n * sqrt(t0 / eps)
    v_ig_vals: list[float] = []
    v_var_vals: list[float] = []
    w_val_scaled: list[float] = []
    for z in z_grid:
        arg1 = -float(z) + vn_norm
        arg2 = -float(z) - vn_norm
        phi1 = 0.5 * math.erfc(-arg1 / math.sqrt(2.0))
        phi2 = 0.5 * math.erfc(-arg2 / math.sqrt(2.0))
        p_ig = phi1 + math.exp(min(2.0 * float(z) * vn_norm, 40.0)) * phi2
        v_ov_eps = -math.log(max(p_ig, 1e-300))
        v_ig_vals.append(v_ov_eps)
        v_var_vals.append(0.5 * float(z) * float(z))
        w_val = 1.0 / (1.0 + (max(v_ov_eps - 10.0, 0.0) ** 2) / 16.0)
        w_val_scaled.append(20.0 * w_val)

    coords_vig = _coords(z_grid, np.array(v_ig_vals))
    coords_var = _coords(z_grid, np.array(v_var_vals))
    coords_wval = _coords(z_grid, np.array(w_val_scaled))
    idx_cut = int(np.argmin(np.abs(np.array(v_ig_vals) - 10.0)))
    z_cut = float(z_grid[idx_cut])
    ribbon_pts = [
        f"({float(z_grid[i]):.4f},{float(v_ig_vals[i]):.6g})"
        for i in range(idx_cut + 1)
    ] + [
        f"({float(z_grid[i]):.4f},{float(v_var_vals[i]):.6g})"
        for i in range(idx_cut, -1, -1)
    ]
    coords_erfc_ribbon = " ".join(ribbon_pts)

    # Prefactor gap caliper at z_gap = 2.40 (V_IG / eps vs d_n^2 / (2 eps t0))
    idx_gap = int(np.argmin(np.abs(z_grid - 2.40)))
    z_gap = float(z_grid[idx_gap])
    y_gap_hi = float(v_ig_vals[idx_gap])
    y_gap_lo = float(v_var_vals[idx_gap])

    # Exact parametric 3D oblique tube cross-sections along c-top Bezier tube
    def _cubic_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], t: float) -> tuple[float, float]:
        mt = 1.0 - t
        return (
            mt**3 * p0[0] + 3.0 * mt**2 * t * p1[0] + 3.0 * mt * t**2 * p2[0] + t**3 * p3[0],
            mt**3 * p0[1] + 3.0 * mt**2 * t * p1[1] + 3.0 * mt * t**2 * p2[1] + t**3 * p3[1],
        )

    def _oblique_ellipse_arcs(
        u_pt: tuple[float, float],
        l_pt: tuple[float, float],
        minor_ratio: float = 0.34,
        n_half: int = 33,
    ) -> tuple[str, str]:
        """Return (front_solid_coords, back_dashed_coords) for a 3D oblique tube cross-section."""
        mx, my = 0.5 * (u_pt[0] + l_pt[0]), 0.5 * (u_pt[1] + l_pt[1])
        rx, ry = 0.5 * (u_pt[0] - l_pt[0]), 0.5 * (u_pt[1] - l_pt[1])
        tx, ty = ry * minor_ratio, -rx * minor_ratio
        if tx < 0.0:
            tx, ty = -tx, -ty
        thetas_front = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_half)
        thetas_back = np.linspace(0.5 * math.pi, 1.5 * math.pi, n_half)
        front_pts = " ".join(
            f"({mx + rx * math.cos(th) + tx * math.sin(th):.4f},{my + ry * math.cos(th) + ty * math.sin(th):.4f})"
            for th in thetas_front
        )
        back_pts = " ".join(
            f"({mx + rx * math.cos(th) + tx * math.sin(th):.4f},{my + ry * math.cos(th) + ty * math.sin(th):.4f})"
            for th in thetas_back
        )
        return front_pts, back_pts

    u_p0, u_p1, u_p2, u_p3 = (9.12, 8.32), (10.75, 8.55), (12.05, 9.65), (12.92, 11.65)
    l_p0, l_p1, l_p2, l_p3 = (9.12, 8.10), (11.15, 8.25), (12.85, 9.32), (13.68, 11.65)
    e1_front, e1_back = _oblique_ellipse_arcs(_cubic_bezier(u_p0, u_p1, u_p2, u_p3, 0.36), _cubic_bezier(l_p0, l_p1, l_p2, l_p3, 0.34), minor_ratio=0.36)
    e2_front, e2_back = _oblique_ellipse_arcs(_cubic_bezier(u_p0, u_p1, u_p2, u_p3, 0.68), _cubic_bezier(l_p0, l_p1, l_p2, l_p3, 0.66), minor_ratio=0.34)
    thetas_exit_front = np.linspace(math.pi, 2.0 * math.pi, 33)
    thetas_exit_back = np.linspace(0.0, math.pi, 33)
    exit_front = " ".join(f"({13.30 + 0.38 * math.cos(th):.4f},{11.65 + 0.09 * math.sin(th):.4f})" for th in thetas_exit_front)
    exit_back = " ".join(f"({13.30 + 0.38 * math.cos(th):.4f},{11.65 + 0.09 * math.sin(th):.4f})" for th in thetas_exit_back)

    h_cm = 13.50
    tex_src = _tikz_preamble(h_cm) + rf"""
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\begin{{pgfinterruptboundingbox}}

% ==================== PANEL (a): COLE-HOPF RESCUE ====================
\node[head] at (0.12,13.10) {{(a) Cole--Hopf gradient rescue}};

% --- a-left: Cole-Hopf lift schematic (P_f -> V) ---
\draw[mathaxis] (0.56,9.22)--(3.56,9.22);
\draw[mathaxis] (0.56,9.22)--(0.56,12.32);
\node[tinytext,anchor=south west,inner sep=1pt] at (0.56,12.32) {{Dual scale ($V,\,P_f$)}};

% Basin dashed boundary lines (pure white canvas)
\draw[mgrey,densely dotted,line width=0.48pt] (0.96,9.22)--(0.96,12.02) (2.22,9.22)--(2.22,12.02);

% Absorbing wall dD
\draw[wire,black!80,line width=0.65pt] (3.24,9.22)--(3.24,12.02);
\node[tinytext,fill=white,inner sep=0.4pt] at (0.80,8.98) {{$x_{{\mathrm{{eq}}}}$}};
\node[tinytext] at (3.24,8.98) {{$\partial D$}};
\draw[wire] (0.80,9.22)--(0.80,9.13);

% Basin end-tick interval caliper below axis + dotted projection drops
\draw[mgrey,densely dotted,line width=0.42pt] (0.96,9.22)--(0.96,8.66) (2.22,9.22)--(2.22,8.66);
\draw[wire,black!75,line width=0.60pt] (0.96,8.66)--(2.22,8.66);
\draw[wire,black!75,line width=0.52pt] (0.96,8.56)--(0.96,8.76) (2.22,8.56)--(2.22,8.76);
\node[tinytext] at (1.59,8.44) {{basin}};

% Underflow floor and flat Pf curve
\draw[black!45,densely dotted,line width=0.45pt] (0.56,9.45)--(3.24,9.45);
\draw[morange,line width=1.15pt] plot coordinates {{{coords_al_p}}};
\draw[fill=white,draw=morange,line width=0.65pt] (3.24,{float(pf_al[-1]):.4f}) circle[radius=1.35pt];
\node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.5pt,anchor=east] at (3.04,11.72) {{$P_f|_{{\partial D}}=1$}};
\node[tinytext,fill=white,inner sep=0.4pt] at (1.85,9.64) {{$P_f\sim e^{{-V/\varepsilon}}$}};

% Smooth Cole-Hopf log potential V curve + tangent-slope right-angle triangle
\draw[mteal,line width=1.25pt] plot coordinates {{{coords_al_v}}};
\draw[fill=mamber,draw=mteal!75!black,line width=0.55pt] (3.24,9.22) circle[radius=1.35pt];
\node[tinytext,anchor=south west] at (0.62,11.90) {{$V = -\varepsilon\log P_f$}};
\node[tinytext] at (3.56,9.34) {{$x$}};

% Slope triangle on V(x) + dashed tangent chord extension
\draw[mteal!65,densely dashed,line width=0.50pt] ({xt1 - 0.25*dx_tri:.4f},{yt1 - 0.25*dy_tri:.4f})--({xt2 + 0.25*dx_tri:.4f},{yt2 + 0.25*dy_tri:.4f});
\draw[wire,mteal!85!black] ({xt1:.4f},{yt1:.4f})--({xt1:.4f},{yt2:.4f})--({xt2:.4f},{yt2:.4f});
\draw[wire,mteal!85!black] ({xt1:.4f},{yt2+0.11:.4f})--({xt1+0.11:.4f},{yt2+0.11:.4f})--({xt1+0.11:.4f},{yt2:.4f});
\fill[mteal!80!black] ({xt1:.4f},{yt1:.4f}) circle[radius=1.1pt] ({xt2:.4f},{yt2:.4f}) circle[radius=1.1pt];
\node[tinytext,fill=white,inner sep=0.4pt,anchor=south west] at ({xt1 + 0.12:.4f},{yt1 - 0.10:.4f}) {{$\nabla_x V = \mathcal{{O}}(1)$}};

% Vertical point-to-point Cole-Hopf lift operator + projected y-axis ticks
\draw[mgrey,densely dotted,line width=0.45pt] (0.56,{y_pf_lift:.4f})--({x_lift:.4f},{y_pf_lift:.4f});
\draw[mgrey,densely dotted,line width=0.45pt] (0.56,{y_v_lift:.4f})--({x_lift:.4f},{y_v_lift:.4f});
\draw[wire,mteal!85!black] (0.49,{y_v_lift:.4f})--(0.56,{y_v_lift:.4f});
\draw[wire,morange!85!black] (0.49,{y_pf_lift:.4f})--(0.56,{y_pf_lift:.4f});
\node[tinytext,anchor=east,inner sep=0.6pt] at (0.47,{y_v_lift:.4f}) {{$V$}};
\node[tinytext,anchor=east,inner sep=0.6pt] at (0.47,{y_pf_lift:.4f}) {{$P_f$}};
\draw[arr,mamber,densely dashed,line width=0.72pt] ({x_lift:.4f},{y_pf_lift + 0.055:.4f})--({x_lift:.4f},{y_v_lift - 0.055:.4f});
\draw[fill=white,draw=morange,line width=0.68pt] ({x_lift:.4f},{y_pf_lift:.4f}) circle[radius=1.35pt];
\draw[fill=mteal,draw=white,line width=0.45pt] ({x_lift:.4f},{y_v_lift:.4f}) circle[radius=1.40pt];
\node[tinytext,fill=white,inner sep=0.8pt,anchor=west] at (1.16,10.32) {{$-\varepsilon\log(\cdot)$}};

% --- a-right: Semi-log gradient rescue plot ---
\node[tinytext,anchor=south west,inner sep=1pt] at (4.92,12.24) {{$|\partial_x(\cdot)|$}};
\node[tinytext,anchor=south east,inner sep=1pt] at (7.94,12.24) {{$\varepsilon \ll 1$}};
\begin{{axis}}[mresult,at={{(4.92cm,9.22cm)}},width=3.02cm,height=2.93cm,
  ymode=log,xmin=-1.52,xmax=0.05,ymin=2.5e-7,ymax=35,
  xtick={{-1.2,-0.6,0}},xticklabels={{$x_-$,$x_+$,$\partial D$}},
  ytick={{1e-6,1e0}},yticklabels={{$e^{{-V/\varepsilon}}$,$\mathcal{{O}}(1)$}},
  xlabel={{State $x\in D$}},
  xlabel style={{at={{(axis description cs:.5,-.15)}},anchor=north}}]
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:-1.20,2.5e-7)--(axis cs:-1.20,35);
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:-0.60,2.5e-7)--(axis cs:-0.60,35);
\draw[black!80,line width=0.58pt] (axis cs:0.0,2.5e-7)--(axis cs:0.0,35);
\node[tinytext] at (axis cs:-0.90,12) {{basin}};

\addplot[mteal,line width=1.15pt] coordinates {{{coords_dv}}};
\addplot[morange,densely dashed,line width=1.00pt] coordinates {{{coords_dp}}};

\node[tinytext,anchor=south west] at (axis cs:-1.46,0.65) {{$|\partial_x V|$}};
\node[tinytext,fill=white,inner sep=0.4pt,anchor=north] at (axis cs:-1.18,2.2e-6) {{$|\partial_x P_f|$}};

% Vertical gradient gain caliper with horizontal end-ticks and open/filled endpoint dots
\draw[wire,mamber,line width=0.58pt] (axis cs:{x_cal_actual - 0.05:.4f},{dp_cal:.6g})--(axis cs:{x_cal_actual + 0.05:.4f},{dp_cal:.6g}) (axis cs:{x_cal_actual - 0.05:.4f},{dv_cal:.6g})--(axis cs:{x_cal_actual + 0.05:.4f},{dv_cal:.6g});
\draw[<->,mamber,line width=0.72pt] (axis cs:{x_cal_actual:.4f},{dp_cal * 1.55:.6g})--(axis cs:{x_cal_actual:.4f},{dv_cal * 0.68:.6g});
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:{x_cal_actual:.4f},{dp_cal:.6g}) circle[radius=1.35pt];
\draw[fill=mteal,draw=white,line width=0.45pt] (axis cs:{x_cal_actual:.4f},{dv_cal:.6g}) circle[radius=1.35pt];
\node[tinytext,fill=white,inner sep=0.4pt,anchor=west] at (axis cs:{x_cal_actual + 0.03:.4f},{y_cal_mid:.6g}) {{$\varepsilon\,e^{{V/\varepsilon}}$}};
\end{{axis}}

% Equation (a) + interpretive micro-note
\node[eq] at (4.07,8.02) {{$\partial_t V - f\cdot\nabla_x V + \tfrac{{1}}{{2}}\|\Sigma^\top\nabla_x V\|_2^2 - \tfrac{{\varepsilon}}{{2}}\mathrm{{tr}}(D_\Sigma\nabla_x^2 V)=0,\quad V|_{{\partial D}}=0$}};
\node[font=\fontsize{{6.4}}{{7.7}}\selectfont] at (4.14,7.58) {{$\mathcal{{L}}_{{\mathrm{{BKE}}}}[P_f]=0 \mapsto \mathcal{{R}}_{{\mathrm{{HJB}}}}[V]=0$ keeps $\mathcal{{O}}(1)$ basin gradients; filled: $V$, open: $P_f$.}};


% ==================== PANEL (b): IG-IC REGULARIZATION ====================
\node[head] at (0.12,7.14) {{(b) Short-time IG-IC regularization}};

% --- b-left: Method-of-images reflection diagram (pure white canvas) ---
\draw[wire,black!80,line width=0.68pt] (2.02,3.26)--(2.02,6.28);
\draw[wire,mgrey,densely dashed] (2.20,3.26)--(2.20,6.28);

\node[tinytext] at (1.12,6.44) {{Domain $D$}};
\node[tinytext] at (2.11,6.44) {{$\partial D$}};
\node[tinytext] at (3.00,6.44) {{Image $D^\ast$}};

% Normal reflection chord with right-angle square at boundary + orthogonal foot + equal-segment ticks
\draw[mgrey,densely dotted,line width=0.50pt] (0.94,4.65)--(3.10,4.65);
\draw[wire,mgrey] (1.46,4.58)--(1.46,4.72) (2.58,4.58)--(2.58,4.72);
\draw[wire] (1.88,4.65)--(1.88,4.79)--(2.02,4.79);
\fill[black!75] (2.02,4.65) circle[radius=1.05pt];

% End-tick interval calipers for d_n on both sides of boundary
\draw[mgrey,densely dotted,line width=0.45pt] (0.94,3.78)--(0.94,4.65);
\draw[mgrey,densely dotted,line width=0.45pt] (3.10,3.78)--(3.10,4.65);
\draw[wire,line width=0.58pt] (0.94,3.78)--(1.98,3.78);
\draw[wire,line width=0.52pt] (0.94,3.69)--(0.94,3.87) (1.98,3.69)--(1.98,3.87);
\node[tinytext,below] at (1.46,3.72) {{$d_n$}};
\draw[wire,line width=0.58pt] (2.06,3.78)--(3.10,3.78);
\draw[wire,line width=0.52pt] (2.06,3.69)--(2.06,3.87) (3.10,3.69)--(3.10,3.87);
\node[tinytext,below] at (2.58,3.72) {{$d_n$}};

% Outward drift vector v_n, mirrored image drift -v_n, and unit normal n
\draw[arr,mamber,line width=0.80pt] (0.94,4.26)--(1.62,4.26);
\node[tinytext,below] at (1.36,4.22) {{$v_n$}};
\draw[arr,mblue!80!black,densely dashed,line width=0.76pt] (3.10,4.26)--(2.42,4.26);
\node[tinytext,below] at (2.74,4.22) {{$-v_n$}};
\draw[arr,morange!85!black,line width=0.72pt] (2.02,5.62)--(2.44,5.62);
\node[tinytext,anchor=north] at (2.40,5.56) {{$\mathbf{{n}}$}};

% Direct and reflected paths to boundary hit
\draw[mteal,line width=0.95pt] (0.94,4.65) .. controls (1.28,5.36) and (1.62,5.02) .. (2.02,5.62);
\draw[mblue,densely dashed,line width=0.95pt] (3.10,4.65) .. controls (2.76,5.36) and (2.42,5.02) .. (2.02,5.62);
\draw[fill=white,draw=mteal,line width=0.70pt] (0.94,4.65) circle[radius=1.5pt];
\node[tinytext,anchor=east] at (0.84,4.65) {{$x_0$}};
\draw[fill=white,draw=mblue,line width=0.70pt] (3.10,4.65) circle[radius=1.5pt];
\node[tinytext,anchor=west] at (3.20,4.65) {{$x_0^\ast$}};
\draw[fill=mamber,draw=black,line width=0.50pt] (2.02,5.62) circle[radius=1.35pt];
\node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.6pt,anchor=east] at (1.78,5.78) {{$x_\tau\in\partial D$}};

\node[tinytext,align=center] at (3.08,6.00) {{$e^{{2d_n v_n/\varepsilon}}$}};
\draw[wire,mblue!70,densely dotted] (2.94,5.82)--(2.66,5.32);
\node[tinytext,align=center] at (2.04,2.94) {{Reflection on $[0,t_0]$: $x_0^\ast = x_0 + 2 d_n\mathbf{{n}}$}};

% --- b-right: V_IG / eps vs Varadhan and w_valid,IC ---
\node[tinytext,anchor=south west,inner sep=1pt] at (4.55,6.30) {{$V_{{\mathrm{{IG}}}}/\varepsilon$}};
\node[tinytext,anchor=south east,inner sep=1pt] at (7.92,6.30) {{$w_{{\mathrm{{valid,IC}}}}$}};
\begin{{axis}}[mresult,at={{(4.55cm,3.26cm)}},width=3.37cm,height=2.96cm,
  xmin=0,xmax=5.8,ymin=0,ymax=24,
  xtick={{0,{z_cut:.3f}}},xticklabels={{$0$,$z_{{\mathrm{{cut}}}}$}},
  ytick={{0,10}},yticklabels={{$0$,$c_{{\mathrm{{cut}}}}$}},
  xlabel={{Normalized $d_n/\sqrt{{\varepsilon t_0}}$}},
  xlabel style={{at={{(axis description cs:.5,-.20)}},anchor=north}}]
\draw[mgrey,densely dotted,line width=0.50pt] (axis cs:0,10)--(axis cs:5.8,10);
\node[tinytext,fill=white,inner sep=0.7pt] at (axis cs:1.55,10.0) {{$V_{{\mathrm{{IG}}}}/\varepsilon = c_{{\mathrm{{cut}}}}$}};
\draw[mgrey,densely dashed,line width=0.50pt] (axis cs:{z_cut:.3f},0)--(axis cs:{z_cut:.3f},24);
\draw[black!75,line width=0.50pt] (axis cs:5.8,0)--(axis cs:5.8,24);
\draw[black!45,densely dotted,line width=0.45pt] (axis cs:{z_cut:.3f},20)--(axis cs:5.8,20);

\addplot[mteal,line width=1.15pt] coordinates {{{coords_vig}}};
\addplot[morange,densely dashed,line width=1.00pt] coordinates {{{coords_var}}};
\addplot[mblue,densely dotted,line width=1.05pt] coordinates {{{coords_wval}}};

% Prefactor gap caliper at z = 2.40 (erfc gap vs Varadhan, vertical end-tick idiom)
\draw[wire,mamber,line width=0.68pt] (axis cs:{z_gap:.3f},{y_gap_lo:.3f})--(axis cs:{z_gap:.3f},{y_gap_hi:.3f});
\draw[wire,mamber,line width=0.58pt] (axis cs:{z_gap - 0.12:.3f},{y_gap_lo:.3f})--(axis cs:{z_gap + 0.12:.3f},{y_gap_lo:.3f}) (axis cs:{z_gap - 0.12:.3f},{y_gap_hi:.3f})--(axis cs:{z_gap + 0.12:.3f},{y_gap_hi:.3f});
\draw[fill=white,draw=morange,line width=0.60pt] (axis cs:{z_gap:.3f},{y_gap_lo:.3f}) circle[radius=1.25pt];
\draw[fill=mteal,draw=white,line width=0.45pt] (axis cs:{z_gap:.3f},{y_gap_hi:.3f}) circle[radius=1.25pt];
\node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.6pt,anchor=east] (erfcgap) at (axis cs:1.93,4.40) {{$\operatorname{{erfc}}$ gap}};
\draw[wire,mamber,densely dotted,line width=0.48pt] (erfcgap.east)--(axis cs:{z_gap:.3f},{0.5*(y_gap_lo + y_gap_hi):.3f});

% Cutoff threshold marker at (z_cut, 10)
\draw[fill=white,draw=black,line width=0.62pt] (axis cs:{z_cut:.3f},10) circle[radius=1.35pt];

\node[tinytext,anchor=east] at (axis cs:2.28,6.7) {{$V_{{\mathrm{{IG}}}}/\varepsilon$}};
\node[tinytext,anchor=west] at (axis cs:4.08,2.55) {{$\tfrac{{d_n^2}}{{2\varepsilon t_0}}$}};
\node[tinytext,fill=none,inner sep=1.0pt,anchor=west] at (axis cs:0.32,14.8) {{valid IC layer}};
\end{{axis}}
\draw[wire,black!75] (7.92,3.26)--(7.98,3.26) (7.92,5.7267)--(7.98,5.7267);
\node[tinytext,anchor=west,inner sep=0.6pt] at (8.00,3.26) {{$0$}};
\node[tinytext,anchor=west,inner sep=0.6pt] at (8.00,5.7267) {{$1$}};

% Equation (b) — shifted right & slightly tighter so leading V is never clipped
\node[font=\fontsize{{5.1}}{{6.4}}\selectfont,align=center] at (4.18,1.86) {{$V_{{\mathrm{{IG}}}}(d_n,v_n,t_0)=-\varepsilon\log\!\Big[\Phi_{{\mathcal{{N}}}}\!\Big(\tfrac{{-d_n+v_n t_0}}{{\sqrt{{\varepsilon t_0}}}}\Big)+e^{{\frac{{2d_n v_n}}{{\varepsilon}}}}\Phi_{{\mathcal{{N}}}}\!\Big(\tfrac{{-d_n-v_n t_0}}{{\sqrt{{\varepsilon t_0}}}}\Big)\Big]\;(\sigma_n{{=}}1)$}};


% ==================== PANEL (c): THEOREM 1 IDENTITY & VARIANCE COLLAPSE ====================
\node[head] at (8.42,13.10) {{(c) Pathwise identity \& variance collapse (Thm.~1)}};

% --- c-top: Space-time Girsanov tube ---
\draw[mathaxis] (9.12,7.62)--(15.96,7.62) node[below left,tinytext,inner sep=1pt] at (15.96,7.58) {{$s$}};
\draw[mathaxis] (9.12,7.62)--(9.12,11.92);
\node[tinytext,anchor=east,inner sep=1pt] at (9.02,11.78) {{$x \in D$}};

% Time horizon s=T and ticks
\draw[mgrey,densely dashed,line width=0.52pt] (15.10,7.62)--(15.10,11.65);
\node[tinytext] at (9.12,7.38) {{$0$}};
\node[tinytext] at (13.30,7.38) {{$\tau_D$}};
\node[tinytext] at (15.10,7.38) {{$T$}};
\draw[wire] (13.30,7.62)--(13.30,7.52);
\draw[wire] (15.10,7.62)--(15.10,7.52);

% Absorbing wall dD and FPFT density f_tau_D(s)
\draw[wire,black!85,line width=0.68pt] (9.12,11.65)--(15.10,11.65);
\node[tinytext] at (10.05,11.98) {{$\partial D$}};

% FPFT density along wall
\draw[mteal,line width=0.95pt] (11.55,11.65)
  .. controls (12.35,11.69) and (12.82,12.30) .. (13.30,12.30)
  .. controls (13.78,12.30) and (14.28,11.71) .. (15.05,11.65);
\draw[mteal!65,densely dotted,line width=0.48pt] (13.30,11.65)--(13.30,12.30);
\node[tinytext,anchor=west] at (13.95,12.22) {{$f_{{\tau_D}}(s)$}};

% Controlled P_tilde exit tube (pure white interior, crisp dashed tube walls)
\draw[mteal!75,densely dashed,line width=0.52pt]
  (9.12,8.32) .. controls (10.75,8.55) and (12.05,9.65) .. (12.92,11.65);
\draw[mteal!75,densely dashed,line width=0.52pt]
  (9.12,8.10) .. controls (11.15,8.25) and (12.85,9.32) .. (13.68,11.65);

% 3D oblique elliptical tube cross-sections + exit footprint on dD (fig:math_projection idiom)
\draw[mteal!55,densely dashed,line width=0.52pt] plot coordinates {{{e1_back}}};
\draw[mteal!80,line width=0.68pt] plot coordinates {{{e1_front}}};
\draw[mteal!55,densely dashed,line width=0.52pt] plot coordinates {{{e2_back}}};
\draw[mteal!80,line width=0.68pt] plot coordinates {{{e2_front}}};
\draw[mteal!55,densely dashed,line width=0.55pt] plot coordinates {{{exit_back}}};
\draw[mteal!85,line width=0.72pt] plot coordinates {{{exit_front}}};

% Controlled paths and control arrows
\draw[mteal,line width=1.05pt]
  (9.12,8.21) .. controls (10.85,8.42) and (12.40,9.55) .. (13.30,11.65);
\node[tinytext,anchor=south,inner sep=0.4pt] at (10.10,8.82) {{$\tilde{{X}}_s$}};
\draw[mteal!75,line width=0.72pt]
  (9.12,8.21) .. controls (10.65,8.35) and (12.10,9.70) .. (13.10,11.65);
\draw[arr,mamber,line width=0.82pt] (11.25,8.92)--(11.90,9.40);
\draw[arr,mamber,line width=0.82pt] (12.35,9.86)--(12.82,10.52);
\node[tinytext,anchor=west] at (12.70,9.92) {{$\sqrt{{\varepsilon}}\Sigma\hat{{u}}_s$}};
\node[tinytext,anchor=west] at (13.78,10.55) {{$\tilde{{\mathbb{{P}}}}$ tube}};

% On-tube HJB residual integral pointer
\node[tinytext,anchor=south] (rhjb) at (10.86,10.02) {{$\tfrac{{1}}{{\varepsilon}}\!\int_0^{{\tau_D\wedge T}}\!\mathcal{{R}}_{{\mathrm{{HJB}}}}\,\mathrm{{d}}s$}};
\draw[wire,mteal!80!black,densely dotted] (rhjb.south)--(11.35,9.26);

% Uncontrolled P trajectory (trapped)
\draw[mgrey,line width=0.85pt]
  (9.12,8.21)
  .. controls (10.35,7.92) and (11.45,8.52) .. (12.55,8.12)
  .. controls (13.55,7.85) and (14.40,8.42) .. (15.10,8.22);
\node[tinytext,anchor=north] at (14.18,8.08) {{$\mathbb{{P}}$ (trapped)}};

% Off-tube collocation miss & boundary discrepancy (orange consistent with rejected outliers)
\node[tinytext,morange!75!black] at (9.52,11.12) {{$\times$}};
\node[tinytext,morange!75!black] at (10.05,10.72) {{$\times$}};
\node[tinytext,morange!75!black] at (9.42,10.66) {{$\times$}};
\node[tinytext,anchor=west] at (9.68,11.12) {{off-tube miss}};
\draw[fill=white,draw=mteal,line width=0.70pt] (9.12,8.21) circle[radius=1.5pt];
\node[tinytext,anchor=east] at (9.02,8.21) {{$x_0$}};
\draw[fill=white,draw=morange,line width=0.75pt] (13.30,11.65) circle[radius=1.65pt];
\node[tinytext,anchor=west] at (13.45,11.38) {{$\delta_{{\mathrm{{BC}}}}/\varepsilon$}};
\draw[mgrey,densely dotted,line width=0.45pt] (13.30,7.62)--(13.30,11.65);
\draw[wire] (13.18,7.62)--(13.18,7.74)--(13.30,7.74);

% --- Vertical projection bridge ---
\draw[arr,mteal!85!black,line width=0.85pt] (12.40,7.22)--(12.40,6.32);
\node[tinytext,fill=white,inner sep=1.2pt] at (12.40,6.78) {{$\delta_{{\mathrm{{BC}}}},\delta_{{\mathrm{{IC}}}}=0,\;\mathcal{{R}}_{{\mathrm{{HJB}}}}\to 0$ on tube}};

% --- c-bottom: Variance collapse on log(Y_hat) ---
\draw[mathaxis] (9.12,3.38)--(15.96,3.38);
\node[tinytext,anchor=north east] at (15.96,3.26) {{$\log\hat{{Y}}$}};
\draw[mathaxis] (9.12,3.38)--(9.12,6.04);
\node[tinytext,anchor=south west,inner sep=1pt] at (9.12,6.04) {{Density}};

% Skewed soft-BC distribution (pure white interior)
\draw[morange,densely dashed,line width=1.05pt] (9.45,3.38)
  .. controls (10.05,3.44) and (10.62,4.70) .. (11.18,4.70)
  .. controls (11.82,4.70) and (12.85,3.54) .. (14.65,3.38);
\draw[morange!70,densely dotted,line width=0.48pt] (11.18,3.38)--(11.18,4.70);
\draw[fill=white,draw=morange,line width=0.68pt] (11.18,3.38) circle[radius=1.35pt];
\node[tinytext,align=center,anchor=south] at (11.05,4.88) {{Unregularized / soft BC\\($\mathrm{{Var}}_{{\tilde{{\mathbb{{P}}}}}} > 0$)}};

% Dirac spike at log Pf(x0, T) + density collapse ray
\draw[arr,mteal!80!black,densely dashed,line width=0.68pt] (12.42,4.35)--(13.52,4.35);
\node[tinytext] at (12.97,4.52) {{collapse}};
\draw[mteal,line width=1.45pt] (13.65,3.38)--(13.65,5.66);
\draw[fill=mteal,draw=white,line width=0.50pt] (13.65,5.66) circle[radius=1.7pt];
\draw[fill=mteal,draw=white,line width=0.45pt] (13.65,3.38) circle[radius=1.35pt];
\draw[wire] (13.65,3.38)--(13.65,3.26);
\node[tinytext] at (13.65,3.08) {{$\log P_f(x_0,T)$}};
\node[tinytext,align=center,anchor=south] at (14.48,5.44) {{Optimal tube\\($\mathrm{{Var}}_{{\tilde{{\mathbb{{P}}}}}}(\hat{{Y}})=0$)}};

% End-tick spread caliper below log Y_hat axis + vertical projection drops (Corollaries 1-2)
\draw[morange!55,densely dotted,line width=0.45pt] (9.48,3.38)--(9.48,2.62) (14.62,3.38)--(14.62,2.62);
\draw[wire,morange!85!black,line width=0.60pt] (9.48,2.62)--(14.62,2.62);
\draw[wire,morange!85!black,line width=0.52pt] (9.48,2.53)--(9.48,2.71) (14.62,2.53)--(14.62,2.71);
\node[tinytext] at (12.05,2.40) {{spread $\propto \|\mathcal{{R}}_{{\mathrm{{HJB}}}}\|_{{L^2(\tilde{{\mathbb{{P}}}})}}/\varepsilon$ (Thm.~1)}};

% Equation (c): 3-Term Truncated [t_min, T] Identity (A)
\node[font=\fontsize{{5.5}}{{6.7}}\selectfont] at (12.42,1.86) {{$\hat{{Y}} = \mathbf{{1}}_{{\{{\sigma=\tau_D\}}}}\tfrac{{d\mathbb{{P}}}}{{d\tilde{{\mathbb{{P}}}}}}\big|_{{\mathcal{{F}}_\sigma}} = \hat{{P}}_f(x_0,T)\exp\!\big(\tfrac{{\delta_{{\mathrm{{BC}}}}+\delta_{{\mathrm{{IC}}}}}}{{\varepsilon}} + \tfrac{{1}}{{\varepsilon}}\!\int_0^{{\sigma}}\!\mathcal{{R}}_{{\mathrm{{HJB}}}}\,\mathrm{{d}}s\big)$}};

% ==================== FULL-WIDTH BOOKTABS FOOTER ====================
\draw[wire,line width=0.60pt] (0.12,1.32)--(16.39,1.32);
\node[font=\fontsize{{5.6}}{{6.8}}\selectfont] at (8.255,0.86) {{$\mathrm{{Var}}_{{\tilde{{\mathbb{{P}}}}}}(\hat{{Y}}) = \begin{{cases}} 0, & \delta_{{\mathrm{{BC}}}}=0\;\wedge\;\delta_{{\mathrm{{IC}}}}=0\;\wedge\;\mathcal{{R}}_{{\mathrm{{HJB}}}}(\tilde{{X}}_s,T-s)=0\;\text{{on }}\tilde{{\mathbb{{P}}}}\text{{-tube (no local-time gap)}}, \\ > 0, & \text{{varying soft-BC (osc}}>0\text{{), }}\delta_{{\mathrm{{IC}}}}\text{{ mismatch, or nonzero on-tube }}\mathcal{{R}}_{{\mathrm{{HJB}}}}\text{{ (Thm.~1)}}. \end{{cases}}$}};
% Bottom footer removed (caption owned by LaTeX)

\end{{pgfinterruptboundingbox}}
\path[use as bounding box] (0,0) rectangle (16.51,{h_cm:.2f});
\end{{tikzpicture}}
\end{{document}}
"""

    pdf_path, png_path = _compile_tikz_figure(tex_src, "fig_mech_cole_hopf_ic", results_dir, out_dir)
    print(f"Saved Mechanism 1 Figure: {pdf_path} and {png_path}")


# ---------------------------------------------------------------------------
# Figure 5: Mechanism 2 - Caustic Cancellation, 4+4 STDE & Corridor Training
# ---------------------------------------------------------------------------
def generate_mechanism_caustic_stde_tube(results_dir: Path, out_dir: Path) -> None:
    """Generate native LaTeX TikZ/PGFPlots Mechanism 2 figure (exact 6.50 in width)."""
    _ = results_dir

    # Analytical caustic cross-section & mirror variance curves (Panel a)
    xs_c = np.linspace(-1.0, 1.0, 65)
    eps_c = 0.20
    v1 = 0.56 - 0.36 * xs_c - 0.06 * xs_c ** 2
    v2 = 0.56 + 0.36 * xs_c - 0.06 * xs_c ** 2
    v_lse = -eps_c * np.log(0.5 * np.exp(-v1 / eps_c) + 0.5 * np.exp(-v2 / eps_c))
    g1 = np.exp(-v1 / eps_c) / (np.exp(-v1 / eps_c) + np.exp(-v2 / eps_c))
    g2 = 1.0 - g1

    def _map_caustic_top(x_arr: np.ndarray, val_arr: np.ndarray) -> str:
        pts = [f"({2.20 + 1.45 * float(x):.4f},{10.22 + 2.10 * float(y):.4f})" for x, y in zip(x_arr, val_arr)]
        return " ".join(pts)

    def _map_caustic_wt(x_arr: np.ndarray, val_arr: np.ndarray) -> str:
        pts = [f"({2.20 + 1.45 * float(x):.4f},{8.50 + 0.92 * float(y):.4f})" for x, y in zip(x_arr, val_arr)]
        return " ".join(pts)

    path_v1 = _map_caustic_top(xs_c, v1)
    path_v2 = _map_caustic_top(xs_c, v2)
    path_vlse = _map_caustic_top(xs_c, v_lse)
    path_g1 = _map_caustic_wt(xs_c, g1)
    path_g2 = _map_caustic_wt(xs_c, g2)

    y_kink = 10.22 + 2.10 * 0.56
    y_lse0 = 10.22 + 2.10 * float(v_lse[32])
    x_tail_c = 0.78
    v1_tail_c = 0.56 - 0.36 * x_tail_c - 0.06 * x_tail_c ** 2
    v2_tail_c = 0.56 + 0.36 * x_tail_c - 0.06 * x_tail_c ** 2
    vlse_tail_c = float(-eps_c * np.log(0.5 * np.exp(-v1_tail_c / eps_c) + 0.5 * np.exp(-v2_tail_c / eps_c)))
    x_cal_c = 2.20 + 1.45 * x_tail_c
    y_v1_tail = 10.22 + 2.10 * v1_tail_c
    y_vlse_tail = 10.22 + 2.10 * vlse_tail_c
    y_cal_mid_c = 0.5 * (y_v1_tail + y_vlse_tail)

    # Exact Boltzmann gradient variance: 0.5 * gamma1 * gamma2 * |dv1 - dv2|^2
    dv1 = -0.36 - 0.12 * xs_c
    dv2 = +0.36 - 0.12 * xs_c
    half_var = 0.5 * g1 * g2 * (dv1 - dv2) ** 2
    var_norm = half_var / max(float(np.max(half_var)), 1e-8)

    # Compact width [5.00..7.16] around x_center=6.08 leaves clean bare axis on right for x-x_c
    pts_pos = " ".join(f"({6.08 + 1.08 * float(x):.4f},{10.35 + 1.02 * float(vn):.4f})" for x, vn in zip(xs_c, var_norm))
    pts_neg = " ".join(f"({6.08 + 1.08 * float(x):.4f},{10.35 - 1.02 * float(vn):.4f})" for x, vn in zip(xs_c, var_norm))

    # 3D oblique elliptical cross-sections inside Panel (c) action-gated corridor B_tube
    def _corridor_bezier(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float], t: float) -> tuple[float, float]:
        mt = 1.0 - t
        return (
            mt**3 * p0[0] + 3.0 * mt**2 * t * p1[0] + 3.0 * mt * t**2 * p2[0] + t**3 * p3[0],
            mt**3 * p0[1] + 3.0 * mt**2 * t * p1[1] + 3.0 * mt * t**2 * p2[1] + t**3 * p3[1],
        )

    def _corridor_ellipse(u_pt: tuple[float, float], l_pt: tuple[float, float], minor_ratio: float = 0.36, n_half: int = 29) -> tuple[str, str]:
        mx, my = 0.5 * (u_pt[0] + l_pt[0]), 0.5 * (u_pt[1] + l_pt[1])
        rx, ry = 0.5 * (u_pt[0] - l_pt[0]), 0.5 * (u_pt[1] - l_pt[1])
        tx, ty = ry * minor_ratio, -rx * minor_ratio
        if tx < 0.0:
            tx, ty = -tx, -ty
        th_f = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_half)
        th_b = np.linspace(0.5 * math.pi, 1.5 * math.pi, n_half)
        f_pts = " ".join(f"({mx + rx * math.cos(th) + tx * math.sin(th):.4f},{my + ry * math.cos(th) + ty * math.sin(th):.4f})" for th in th_f)
        b_pts = " ".join(f"({mx + rx * math.cos(th) + tx * math.sin(th):.4f},{my + ry * math.cos(th) + ty * math.sin(th):.4f})" for th in th_b)
        return f_pts, b_pts

    cu0, cu1, cu2, cu3 = (10.36, 3.88), (11.68, 4.00), (13.12, 4.24), (14.55, 4.50)
    cl0, cl1, cl2, cl3 = (10.36, 3.48), (11.68, 3.52), (13.12, 3.66), (14.55, 3.84)
    ce1_f, ce1_b = _corridor_ellipse(_corridor_bezier(cu0, cu1, cu2, cu3, 0.34), _corridor_bezier(cl0, cl1, cl2, cl3, 0.34))
    ce2_f, ce2_b = _corridor_ellipse(_corridor_bezier(cu0, cu1, cu2, cu3, 0.72), _corridor_bezier(cl0, cl1, cl2, cl3, 0.72))
    th_ef = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 29)
    th_eb = np.linspace(0.5 * math.pi, 1.5 * math.pi, 29)
    ce_wall_f = " ".join(f"({14.55 + 0.06 * math.cos(th):.4f},{4.17 + 0.33 * math.sin(th):.4f})" for th in th_ef)
    ce_wall_b = " ".join(f"({14.55 + 0.06 * math.cos(th):.4f},{4.17 + 0.33 * math.sin(th):.4f})" for th in th_eb)

    h_cm = 13.50
    tex_src = _tikz_preamble(h_cm) + rf"""
\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\begin{{pgfinterruptboundingbox}}

% ==================== PANEL (a): CAUSTIC VARIANCE CANCELLATION ====================
\node[head] at (0.12,13.10) {{(a) Caustic variance cancellation (Prop.~1)}};

% --- a-left: Intersecting sheets V1, V2 -> smooth Boltzmann LSE + weights ---
\draw[mathaxis] (0.62,10.22)--(3.86,10.22);
\draw[mathaxis] (0.62,10.22)--(0.62,12.42);
\node[tinytext,anchor=south west,inner sep=1pt] at (0.54,12.48) {{Value sheets}};
\draw[wire] (0.56,{y_kink:.4f})--(0.62,{y_kink:.4f});
\draw[mgrey,densely dotted,line width=0.48pt] (2.20,8.50)--(2.20,12.16);
\draw[mgrey,densely dotted,line width=0.45pt] (0.62,{y_kink:.4f})--(2.20,{y_kink:.4f});

\draw[mblue,densely dashed,line width=1.00pt] plot coordinates {{{path_v1}}};
\draw[morange,densely dashed,line width=1.00pt] plot coordinates {{{path_v2}}};
\draw[mteal,line width=1.25pt] plot coordinates {{{path_vlse}}};

% Smooth LSE tangency dot at caustic x_c = 2.20 + tail +eps*log(2) offset caliper at x_cal_c
\draw[fill=mteal,draw=white,line width=0.45pt] (2.20,{y_lse0:.4f}) circle[radius=1.35pt];
\draw[wire,mamber,line width=0.68pt] ({x_cal_c:.4f},{y_v1_tail:.4f})--({x_cal_c:.4f},{y_vlse_tail:.4f});
\draw[wire,mamber,line width=0.58pt] ({x_cal_c - 0.08:.4f},{y_v1_tail:.4f})--({x_cal_c + 0.08:.4f},{y_v1_tail:.4f}) ({x_cal_c - 0.08:.4f},{y_vlse_tail:.4f})--({x_cal_c + 0.08:.4f},{y_vlse_tail:.4f});
\draw[fill=white,draw=black,line width=0.62pt] ({x_cal_c:.4f},{y_v1_tail:.4f}) circle[radius=1.35pt];
\draw[fill=mteal,draw=white,line width=0.45pt] ({x_cal_c:.4f},{y_vlse_tail:.4f}) circle[radius=1.35pt];
\draw[<->,black!75,line width=0.52pt] (2.20,{y_kink:.4f}) ++(42:0.32cm) arc[start angle=42,end angle=138,radius=0.32cm];
\node[tinytext,fill=white,inner sep=0.5pt] at (2.20,11.90) {{$\Delta\nabla V$}};
\node[tinytext,fill=white,inner sep=0.6pt,anchor=west] at ({x_cal_c + 0.09:.4f},{y_cal_mid_c:.4f}) {{$+\varepsilon\log 2$}};
\node[tinytext,anchor=south] at (0.98,12.02) {{$V_1$}};
\node[tinytext,anchor=south] at (3.42,12.02) {{$V_2$}};
\node[tinytext] at (2.20,10.88) {{$\hat{{V}}_\Phi$ (LSE)}};
\node[tinytext] at (2.34,12.24) {{Caustic $\mathcal{{C}}$}};

% Softmax weight strip below + colliding characteristics
\draw[mathaxis] (0.62,8.50)--(3.86,8.50);
\draw[mathaxis] (0.62,8.50)--(0.62,9.66);
\node[tinytext,anchor=south west,inner sep=1pt] at (0.62,9.66) {{$\gamma_m(x)$}};
\draw[mgrey,densely dotted,line width=0.45pt] (0.62,8.96)--(2.20,8.96);
\draw[wire] (0.56,8.50)--(0.62,8.50) (0.56,9.42)--(0.62,9.42);
\node[tinytext,anchor=east] at (0.55,8.50) {{$0$}};
\node[tinytext,anchor=east] at (0.55,9.42) {{$1$}};
\draw[mblue,line width=0.95pt] plot coordinates {{{path_g1}}};
\draw[morange,line width=0.95pt] plot coordinates {{{path_g2}}};
\draw[fill=white,draw=black,line width=0.60pt] (2.20,8.96) circle[radius=1.35pt];
\node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.6pt,anchor=west] at (2.34,9.10) {{$\tfrac{{1}}{{2}}$}};
\draw[arr,mblue!80!black,line width=0.68pt] (0.95,8.28)--(1.96,8.28);
\draw[arr,morange!80!black,line width=0.68pt] (3.45,8.28)--(2.44,8.28);
\node[tinytext,fill=white,inner sep=0.6pt] at (2.20,8.28) {{$x_c$}};
\node[tinytext] at (2.20,8.02) {{colliding characteristics}};

% --- a-right: Mirror variance cancellation bells ---
\draw[mathaxis] (4.72,10.35)--(8.00,10.35);
\node[tinytext,anchor=east,inner sep=0.6pt] at (4.67,10.35) {{$0$}};
\node[tinytext,anchor=south east,inner sep=1pt] at (8.00,10.44) {{$x-x_c$}};
\draw[mathaxis] (6.08,9.12)--(6.08,11.62);
\node[tinytext,anchor=south west,inner sep=1pt] at (4.72,12.42) {{Variance balance}};

\draw[mblue,line width=1.05pt] plot coordinates {{{pts_pos}}};
\draw[morange,line width=1.05pt] plot coordinates {{{pts_neg}}};
\draw[mteal,line width=1.35pt] (4.94,10.35)--(7.22,10.35);
\draw[fill=mteal,draw=white,line width=0.35pt] (6.08,10.35) circle[radius=1.25pt];
\draw[fill=mblue,draw=white,line width=0.40pt] (6.08,11.37) circle[radius=1.25pt];
\draw[fill=morange,draw=white,line width=0.40pt] (6.08,9.33) circle[radius=1.25pt];
\draw[wire,mblue!85!black,line width=0.55pt] (6.00,11.37)--(6.16,11.37);
\draw[wire,morange!85!black,line width=0.55pt] (6.00,9.33)--(6.16,9.33);
\node[tinytext] at (6.36,10.74) {{$+$}};
\node[tinytext] at (6.36,9.96) {{$-$}};

\node[tinytext,align=center,anchor=south] at (6.08,11.68) {{$+\tfrac{{1}}{{2}}\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V)$\\(viscous Laplacian)}};
\node[tinytext,align=center,anchor=north] at (6.08,9.06) {{$-\tfrac{{1}}{{2}}\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V)$\\(quadratic control)}};
\node[tinytext,fill=white,inner sep=1pt,anchor=east] at (5.16,10.34) {{$\text{{sum}}\equiv 0$}};
\node[tinytext] at (6.08,8.02) {{Filled: smooth LSE; open: sheet tail / $\gamma=\tfrac{{1}}{{2}}$.}};

% Equation (a)
\node[eq] at (4.07,7.46) {{$\mathcal{{R}}_{{\mathrm{{HJB}}}}[\hat{{V}}_\Phi] = \sum_{{m=1}}^M \gamma_m\mathcal{{R}}_{{\mathrm{{HJB}}}}[V_m] + \tfrac{{1}}{{2}}\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V) - \tfrac{{1}}{{2}}\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V)$}};


% ==================== PANEL (b): SPLIT RADEMACHER-SIGMA STDE ====================
\node[head] at (8.42,13.10) {{(b) Doubly unbiased split Rademacher--$\Sigma$ STDE}};

% --- b-left: Orthogonal split Rademacher probe lattice + 1D bias-shift axis (frameless) ---
\node[font=\fontsize{{6.9}}{{10.2}}\selectfont,align=center,text width=3.74cm] (adj) at (10.38,12.22) {{Adjoint $\nabla_x\hat{{V}}_\Phi$, $\;\boldsymbol{{\eta}}\in\{{\pm 1\}}^q$\\$\mathbb{{E}}[(\Sigma\boldsymbol{{\eta}})(\Sigma\boldsymbol{{\eta}})^\top]=D_\Sigma$}};

% Bank A: bipolar Rademacher focal probes (frameless)
\node[font=\fontsize{{6.2}}{{7.4}}\selectfont] at (9.13,11.08) {{Bank $A$ ($K/2$)}};
\node[font=\fontsize{{6.1}}{{7.3}}\selectfont] at (9.13,10.76) {{$\mathbf{{v}}\!=\!\Sigma\boldsymbol{{\eta}}\;(Z^{{(A)}})$}};
\draw[mgrey!75,line width=0.42pt] (8.48,10.42)--(9.78,10.42);
\foreach \xp/\dy in {{8.64/0.13,8.97/-0.13,9.30/0.13,9.63/-0.13}}{{
  \draw[mteal!85!black,line width=0.68pt] (\xp,10.42)--(\xp,{{10.42+\dy}});
  \draw[fill=mteal,draw=white,line width=0.35pt] (\xp,{{10.42+\dy}}) circle[radius=1.05pt];
}}

% Center orthogonality divider
\draw[mgrey,densely dotted,line width=0.52pt] (10.38,10.18)--(10.38,11.28);
\node[tinytext,fill=white,inner sep=0.6pt] at (10.38,10.88) {{$\perp$}};
\node[font=\fontsize{{6.0}}{{7.2}}\selectfont,fill=white,inner sep=0.4pt] at (10.38,10.50) {{indep.}};

% Bank B: bipolar Rademacher charcoal probes (frameless)
\node[font=\fontsize{{6.2}}{{7.4}}\selectfont] at (11.63,11.08) {{Bank $B$ ($K/2$)}};
\node[font=\fontsize{{6.1}}{{7.3}}\selectfont] at (11.63,10.76) {{$\mathbf{{v}}\!=\!\Sigma\boldsymbol{{\eta}}\;(Z^{{(B)}})$}};
\draw[mgrey!75,line width=0.42pt] (10.98,10.42)--(12.28,10.42);
\foreach \xp/\dy in {{11.12/-0.13,11.45/0.13,11.78/0.13,12.11/-0.13}}{{
  \draw[mamber!85!black,line width=0.68pt] (\xp,10.42)--(\xp,{{10.42+\dy}});
  \draw[fill=mamber,draw=white,line width=0.35pt] (\xp,{{10.42+\dy}}) circle[radius=1.05pt];
}}

% Split routing into probes -> bilinear Jet2 product
\draw[arr] (adj.south) -- ++(0,-0.20) -| (9.13,11.30);
\draw[arr] (adj.south) -- ++(0,-0.20) -| (11.63,11.30);

\node[font=\fontsize{{6.9}}{{10.2}}\selectfont,align=center,text width=3.74cm] (unb) at (10.38,9.38) {{$\mathrm{{Jet}}_2\!\implies\!\mathcal{{R}}_{{K/2}}^{{(A)}}\mathcal{{R}}_{{K/2}}^{{(B)}}$\\Unbiased: $\mathbb{{E}}[\cdot]=\mathcal{{R}}_{{\mathrm{{HJB}}}}^2$}};
\draw[arr,mteal!85!black] (9.13,10.18)--(9.13,9.74);
\draw[arr,mamber!85!black] (11.63,10.18)--(11.63,9.74);

% 1D expectation comparison axis (unbiased filled dot vs biased open dot)
\draw[mathaxis] (8.62,8.24)--(12.16,8.24);
\draw[arr,morange!85!black,densely dashed,line width=0.70pt] (9.62,8.24)--(11.10,8.24);
\draw[fill=mteal,draw=white,line width=0.45pt] (9.42,8.24) circle[radius=1.55pt];
\draw[fill=white,draw=morange,line width=0.72pt] (11.30,8.24) circle[radius=1.55pt];
\node[tinytext,anchor=south] at (9.42,8.36) {{$\mathcal{{R}}_{{\mathrm{{HJB}}}}^2$}};
\node[tinytext,anchor=south] at (11.30,8.36) {{$\mathcal{{R}}^2+\mathrm{{Var}}$}};
\draw[morange!55,densely dotted,line width=0.45pt] (9.42,8.24)--(9.42,8.00) (11.30,8.24)--(11.30,8.00);
\draw[wire,morange!85!black,line width=0.58pt] (9.42,8.00)--(11.30,8.00);
\draw[wire,morange!85!black,line width=0.50pt] (9.42,7.92)--(9.42,8.08) (11.30,7.92)--(11.30,8.08);
\node[tinytext] at (10.36,7.86) {{single-batch $\mathrm{{Var}}(\mathcal{{R}}_K)$ bias}};

% --- b-right: PGFPlots JVP asymptotic scaling ---
\node[tinytext,anchor=south west,inner sep=1pt] at (13.06,12.24) {{$\mathrm{{Jet}}_2$ trace calls}};
\begin{{axis}}[mresult,at={{(13.06cm,8.56cm)}},width=3.20cm,height=3.50cm,
  xmin=0,xmax=53,ymin=0,ymax=55,
  xtick={{8,46}},xticklabels={{$K$,$d$}},
  ytick={{8,46}},yticklabels={{$K$,$d$}},
  xlabel={{Dimension $d$}},
  xlabel style={{at={{(axis description cs:.5,-.12)}},anchor=north}}]
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:8,0)--(axis cs:8,8)--(axis cs:0,8);
\draw[mgrey,densely dotted,line width=0.45pt] (axis cs:46,0)--(axis cs:46,8) (axis cs:0,46)--(axis cs:46,46);
\addplot[morange,densely dashed,line width=1.05pt] coordinates {{(1,1)(50,50)}};
\addplot[mteal,line width=1.20pt] coordinates {{(1,8)(50,8)}};
\draw[fill=white,draw=black,line width=0.65pt] (axis cs:8,8) circle[radius=1.55pt];
\node[tinytext,fill=white,fill opacity=0.94,text opacity=1,inner sep=0.6pt,anchor=west] at (axis cs:2.2,12.8) {{$d=K$}};

% Speedup caliper at dimension d=46 with horizontal end-ticks and open/filled endpoint dots
\draw[wire,mamber,line width=0.58pt] (axis cs:44.5,46)--(axis cs:47.5,46) (axis cs:44.5,8)--(axis cs:47.5,8);
\draw[<->,mamber,line width=0.72pt] (axis cs:46,10.5)--(axis cs:46,43.5);
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:46,46) circle[radius=1.35pt];
\draw[fill=mteal,draw=white,line width=0.45pt] (axis cs:46,8) circle[radius=1.35pt];
\node[tinytext,fill=white,inner sep=0.8pt,align=right,anchor=east] at (axis cs:44.5,22.0) {{$\mathcal{{O}}(d/K)$\\speedup}};

\node[tinytext,anchor=south east] at (axis cs:38,39) {{Autograd $d$ sweeps}};
\node[tinytext,anchor=north] at (axis cs:29.5,6.6) {{Split STDE $K$ sweeps}};
\end{{axis}}

% Equation (b)
\node[eq] at (12.40,7.40) {{$\mathbb{{E}}_{{Z^{{(A)}}\perp Z^{{(B)}}}}\big[\mathcal{{R}}_{{K/2}}(Z^{{(A)}})\,\mathcal{{R}}_{{K/2}}(Z^{{(B)}})\big]=\mathcal{{R}}_{{\mathrm{{HJB}}}}^2$}};


% ==================== PANEL (c): TWO-PHASE CORRIDOR TRAINING ====================
\node[head] at (0.12,6.60) {{(c) Two-phase corridor curriculum \& multi-horizon foliation}};

% Phase I | Phase II boundary marker
\draw[mgrey,densely dotted,line width=0.55pt] (2.66,2.46)--(2.66,6.08);
\node[tinytext,anchor=west] at (0.18,6.06) {{Phase I}};
\node[tinytext,anchor=west] at (2.84,6.06) {{Phase II: closed-loop corridor refresh}};

% Stage 1: Warm-Up (frameless open typography, explicit spacing -> ov=0)
\node[tinytext,align=center] (p1h) at (1.30,4.30) {{\textbf{{Warm-Up}}}};
\node[tinytext,align=center] (p1m) at (1.30,3.90) {{Global $\mu_0$ + IG-IC}};
\node[tinytext,align=center] (p1b) at (1.30,3.46) {{initializes $\Phi^{{(0)}}$}};

% Stage 2: Convex Mixture Junction (+)
\draw[wire,fill=white] (4.08,3.90) circle[radius=0.28cm];
\node[eq] at (4.08,3.90) {{$+$}};
\draw[arr,mblue!85!black] (2.48,3.90)--(3.78,3.90);
\node[tinytext,anchor=south,fill=white,inner sep=0.4pt] at (3.22,4.04) {{$1-\alpha_{{\mathrm{{tube}}}}$}};

% Stage 3: Tilted Multi-Horizon Foliation Slabs (t1, t2, T)
\fill[white]  (5.18,2.84)--(5.96,2.84)--(6.48,4.74)--(5.70,4.74)--cycle;
\draw[black!45,line width=0.48pt] (5.18,2.84)--(5.96,2.84)--(6.48,4.74)--(5.70,4.74)--cycle;
\fill[white]  (6.62,2.84)--(7.40,2.84)--(7.92,4.74)--(7.14,4.74)--cycle;
\draw[black!45,line width=0.48pt] (6.62,2.84)--(7.40,2.84)--(7.92,4.74)--(7.14,4.74)--cycle;
\fill[white] (8.06,2.84)--(8.84,2.84)--(9.36,4.74)--(8.58,4.74)--cycle;
\draw[black!45,line width=0.48pt] (8.06,2.84)--(8.84,2.84)--(9.36,4.74)--(8.58,4.74)--cycle;

% Horizon axis beneath foliation slabs
\draw[mathaxis] (4.92,2.68)--(9.52,2.68);
\node[tinytext,anchor=west,inner sep=1pt] at (9.55,2.68) {{$t$}};
\draw[wire] (5.58,2.68)--(5.58,2.60) (7.02,2.68)--(7.02,2.60) (8.46,2.68)--(8.46,2.60);
\node[tinytext] at (5.58,2.44) {{$t_1$ ($w_1$)}};
\node[tinytext] at (7.02,2.44) {{$t_2$ ($w_2$)}};
\node[tinytext] at (8.46,2.44) {{$T$ ($w_3$)}};

% Controlled Girsanov trajectories crossing foliation slabs + slab intersection dots
\draw[arr,mteal,line width=1.00pt] (4.38,3.90)--(5.24,3.90)
  .. controls (6.28,3.96) and (7.48,4.14) .. (9.52,4.34);
\draw[arr,mteal!75,line width=0.80pt] (5.04,3.52)
  .. controls (6.22,3.58) and (7.62,3.70) .. (9.52,3.78);
\foreach \px/\py in {{5.86/3.95,7.32/4.11,8.78/4.27,5.76/3.57,7.22/3.68,8.68/3.75}}{{
  \draw[fill=mteal,draw=white,line width=0.35pt] (\px,\py) circle[radius=1.20pt];
}}
\node[tinytext,anchor=south] at (7.36,4.90) {{Girsanov flow $\tilde{{f}} = f - D_\Sigma\nabla_x\hat{{V}}_{{\Phi^{{(k)}}}}$}};

% Stage 4: Action-gated corridor B_tube + boundary hit density (frameless, pure white)
\draw[mteal,densely dashed,line width=0.60pt]
  (10.36,3.88) .. controls (11.68,4.00) and (13.12,4.24) .. (14.55,4.50);
\draw[mteal,densely dashed,line width=0.60pt]
  (10.36,3.48) .. controls (11.68,3.52) and (13.12,3.66) .. (14.55,3.84);
\draw[mteal!55,densely dashed,line width=0.48pt] plot coordinates {{{ce1_b}}};
\draw[mteal!80,line width=0.64pt] plot coordinates {{{ce1_f}}};
\draw[mteal!55,densely dashed,line width=0.48pt] plot coordinates {{{ce2_b}}};
\draw[mteal!80,line width=0.64pt] plot coordinates {{{ce2_f}}};
\draw[mteal!55,densely dashed,line width=0.50pt] plot coordinates {{{ce_wall_b}}};
\draw[mteal!85,line width=0.70pt] plot coordinates {{{ce_wall_f}}};

% Accepted corridor dots inside tube
\foreach \px/\py in {{10.80/3.68,11.38/3.74,11.98/3.84,12.62/3.92,13.18/4.01,13.86/4.11,14.24/4.17}}{{
  \draw[fill=mteal,draw=white,line width=0.35pt] (\px,\py) circle[radius=1.25pt];
}}
% Rejected high-action outliers outside tube
\foreach \px/\py in {{13.55/4.58,14.18/4.67,11.90/3.04,13.05/3.08,14.05/3.22}}{{
  \node[tinytext,black!55] at (\px,\py) {{$\times$}};
}}
\node[tinytext,anchor=west] at (10.46,4.60) {{rejected ($\hat{{V}}_\Phi/\varepsilon > c_{{\max}}$)}};
\node[tinytext,fill=white,fill opacity=0.92,text opacity=1,inner sep=0.8pt] (vgate) at (11.38,3.06) {{$\hat{{V}}_\Phi/\varepsilon = c_{{\max}}$}};
\draw[wire,mteal!80!black,densely dotted] (vgate.north)--(11.66,3.54);
\node[tinytext,anchor=south] at (12.46,2.44) {{Corridor $\mathcal{{B}}_{{\mathrm{{tube}}}}$ ($\hat{{V}}_\Phi/\varepsilon \leq c_{{\max}}$, geom.-aware)}};

% Clean boundary wall dD and hit density bell on right (no hatch, no grey fill)
\draw[wire,black!85,line width=0.68pt] (14.55,2.76)--(14.55,4.84);
\draw[mteal,line width=0.95pt] (14.55,3.42) .. controls (14.66,3.72) and (15.72,3.94) .. (15.72,4.17)
  .. controls (15.72,4.40) and (14.66,4.62) .. (14.55,4.84);
\draw[mteal!65,densely dotted,line width=0.48pt] (14.55,4.17)--(15.72,4.17);
\draw[wire,mteal!75!black] (14.55,4.27)--(14.65,4.27)--(14.65,4.17);
\node[tinytext,anchor=south] at (14.55,4.88) {{$\partial D$}};
\node[tinytext,anchor=west] at (14.76,3.12) {{exit density}};

% Direct horizontal handoff arrow from slabs into corridor mouth
\draw[arr,mteal,line width=0.88pt] (9.58,3.68)--(10.30,3.68);
\node[tinytext,anchor=south,inner sep=0.6pt] at (9.94,3.82) {{$\tilde{{X}}_{{t_j}}$}};

% Overhead Closed-Loop Live Feedback Arc (matches code: live parameters harvest B_tube)
\node[tinytext,fill=white,inner xsep=1.2mm,inner ysep=0.6mm] (ema) at (8.60,5.72) {{live $\Phi^{{(k)}}$ rollout}};
\draw[arr,mamber,densely dashed,line width=0.82pt] (12.46,4.86) |- (ema.east);
\draw[arr,mamber,densely dashed,line width=0.82pt] (ema.west) -| (4.08,4.20);
\node[tinytext,anchor=west] at (4.22,5.56) {{$\alpha_{{\mathrm{{tube}}}}\in(0,1)$}};
\node[tinytext,anchor=west] at (12.58,5.32) {{refresh}};

% Equation (c)
\node[eq] at (8.255,1.84) {{$\mu^{{(k+1)}} = (1-\alpha_{{\mathrm{{tube}}}})\mu_0 + \alpha_{{\mathrm{{tube}}}}\,\mathcal{{B}}_{{\mathrm{{tube}}}}\!\big(\Phi^{{(k)}};\,\hat{{V}}_\Phi/\varepsilon \leq c_{{\max}}\big),\qquad \sum_j w_j = 1$}};

% ==================== FULL-WIDTH BOOKTABS SUMMARY ====================
\draw[wire,line width=0.65pt] (0.12,1.36)--(16.39,1.36);
\node[tinytext] at (2.84,1.16) {{\textbf{{(a) Caustic LSE}}}};
\node[tinytext] at (8.255,1.16) {{\textbf{{(b) Split STDE}}}};
\node[tinytext] at (13.67,1.16) {{\textbf{{(c) Live Corridor}}}};
\draw[wire,line width=0.38pt] (0.12,0.96)--(16.39,0.96);
\node[tinytext] at (2.84,0.70) {{$\operatorname{{Var}}_\gamma(\Sigma^\top\nabla V)$ cancels (Prop.~1)}};
\node[tinytext] at (8.255,0.70) {{$\mathbb{{E}}[\mathcal{{R}}_{{K/2}}^{{(A)}}\mathcal{{R}}_{{K/2}}^{{(B)}}]=\mathcal{{R}}_{{\mathrm{{HJB}}}}^2$, $K$ sweeps}};
\node[tinytext] at (13.67,0.70) {{$\hat{{V}}_\Phi/\varepsilon\leq c_{{\max}}$, $\alpha_{{\mathrm{{tube}}}}\in(0,1)$, $\{{t_j,w_j\}}$}};
% Bottom footer removed (caption owned by LaTeX)

\end{{pgfinterruptboundingbox}}
\path[use as bounding box] (0,0) rectangle (16.51,{h_cm:.2f});
\end{{tikzpicture}}
\end{{document}}
"""

    pdf_path, png_path = _compile_tikz_figure(tex_src, "fig_mech_caustic_stde_tube", results_dir, out_dir)
    print(f"Saved Mechanism 2 Figure: {pdf_path} and {png_path}")


def main() -> None:
    results_dir = ROOT_DIR / "results"
    out_dir = results_dir / "figures"
    generate_positioning_figure(results_dir, out_dir)
    generate_mechanism_cole_hopf_ic(results_dir, out_dir)
    generate_mechanism_caustic_stde_tube(results_dir, out_dir)


if __name__ == "__main__":
    main()
