"""Generate Figure 1 (Nature-grade LD-PI-DeepONet architecture) and Figure 2 (empirical overview)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.path import Path as MPath
import matplotlib.pyplot as plt
import numpy as np

mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "serif"
mpl.rcParams["font.serif"] = ["Times New Roman", "Times", "STIXGeneral"]

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import fig_utils as fu  # noqa: E402
import pub_style  # noqa: E402

C_INK = fu.BLACK
C_EDGE = "#4A5A6D"
C_SLATE = "#39485C"
C_HAIR = "#CFD9E3"
C_SHADOW = "#E8EEF3"
C_BG_SUBTLE = "#F9FBFB"
C_BLUE = "#1A4D8A"
C_TEAL = "#0A7B6A"
C_ORANGE = "#C44519"

STAGE_HDR_FILLS = {
    C_BLUE: "#E3EDF8",
    C_TEAL: "#DCEFE9",
    C_ORANGE: "#F9E7DB",
}

STAGE_HDR_GRADS = {
    C_BLUE: ("#E3EDF8", "#F7FAFE"),
    C_TEAL: ("#DCEFE9", "#F5FBF9"),
    C_ORANGE: ("#F9E7DB", "#FDF9F6"),
}

CARD_HDR_FILLS = {
    C_BLUE: "#EBF2FA",
    C_TEAL: "#E6F5F0",
    C_ORANGE: "#FBEFE6",
    C_SLATE: "#E9EEF4",
}

CARD_HDR_GRADS = {
    C_BLUE: ("#EBF2FA", "#FAFDFE"),
    C_TEAL: ("#E6F5F0", "#F8FDFB"),
    C_ORANGE: ("#FBEFE6", "#FEFBF8"),
    C_SLATE: ("#E9EEF4", "#FAFCFD"),
}

STAGE_BODY_GRADS = {
    C_BLUE: ("#F5F9FD", "#FFFFFF"),
    C_TEAL: ("#F3FAF8", "#FFFFFF"),
    C_ORANGE: ("#FDF8F4", "#FFFFFF"),
}


def _load_b1_b4_tail_metrics(
    results_dir: Path,
) -> tuple[dict[str, dict[str, tuple[float, float]]], dict[str, dict[str, object]], tuple[float, float]]:
    """Load 3-seed tail LRE, 3-seed IS certification VRF/ESS, and latency range from multiseed_summary.json."""
    with (results_dir / "multiseed_summary.json").open("r", encoding="utf-8") as f:
        ms = json.load(f)["benchmarks"]
    fp_path = results_dir / "revision_fair_parity_3seed.json"
    fp_data = json.loads(fp_path.read_text(encoding="utf-8"))["benchmarks"] if fp_path.exists() else {}
    conv_json_map = {
        "b2": ("rev_b2_converged.json", "models_3seed"),
        "b3": ("rev_b3_converged.json", "models_3seed"),
        "b4": ("rev_b4_tight_neutral.json", "d8_3seed"),
    }
    conv_data: dict[str, dict[str, dict[str, float]]] = {}
    for bk_c, (fn_c, key_c) in conv_json_map.items():
        pc = results_dir / fn_c
        if pc.exists():
            raw_c = json.loads(pc.read_text(encoding="utf-8"))
            conv_data[bk_c] = raw_c[key_c]["models"] if key_c == "d8_3seed" else raw_c[key_c]

    labels = {
        "b1": "B1 (1D Kramers)",
        "b2": "B2 (2D Hypoelliptic)",
        "b3": "B3 (2D RUL)",
        "b4": "B4 (8D Coupled Chain)",
    }
    keys = {
        "vanilla": "vanilla_bke",
        "piratenet": "piratenet_bke",
        "piratenet_hjb": "piratenet_hjb",
        "piratenet_hjb_hardbc": "piratenet_hjb_hardbc",
        "donis": "donis_bke",
        "mv": "mv_deeponet",
        "ce_hjb": "ce_hjb",
        "score": "score_logpde",
        "score_hardbc": "score_logpde_hardbc",
        "deepokan": "deepokan_hjb",
        "hjb_donis": "hjb_donis",
        "ld": "ld_full",
    }
    out: dict[str, dict[str, tuple[float, float]]] = {}
    lats: list[float] = []
    is_cert: dict[str, dict[str, object]] = {}
    m_files = {
        "b1": "milestone1_metrics.json",
        "b2": "milestone2_metrics.json",
        "b3": "milestone3_metrics.json",
        "b4": "milestone4_metrics.json",
    }
    for bk, lbl in labels.items():
        mth = ms[bk]["methods"]
        fp_mth = fp_data.get(bk, {}).get("methods", {})
        cv_mth = conv_data.get(bk, {})
        row_out: dict[str, tuple[float, float]] = {}
        for short, full in keys.items():
            fp_alt = full + "_FP"
            if fp_alt in cv_mth:
                row_out[short] = (float(cv_mth[fp_alt]["lre_tail_mean"]), float(cv_mth[fp_alt]["lre_tail_std"]))
            elif full == "deepokan_hjb" and "cheby_deepokan_hjb_FP" in cv_mth:
                row_out[short] = (
                    float(cv_mth["cheby_deepokan_hjb_FP"]["lre_tail_mean"]),
                    float(cv_mth["cheby_deepokan_hjb_FP"]["lre_tail_std"]),
                )
            elif full in cv_mth:
                row_out[short] = (float(cv_mth[full]["lre_tail_mean"]), float(cv_mth[full]["lre_tail_std"]))
            elif full in fp_mth and "lre_1e-6_1e-4" in fp_mth[full]:
                row_out[short] = (
                    float(fp_mth[full]["lre_1e-6_1e-4"]["mean"]),
                    float(fp_mth[full]["lre_1e-6_1e-4"]["std"]),
                )
            else:
                row_out[short] = (
                    float(mth[full]["lre_1e-6_1e-4"]["mean"]),
                    float(mth[full]["lre_1e-6_1e-4"]["std"]),
                )
        out[lbl] = row_out
        lats.append(float(mth["ld_full"]["latency_ms_per_query"]["mean"]))

        cert = ms[bk]["is_certification"]
        with (results_dir / m_files[bk]).open("r", encoding="utf-8") as mf:
            ev = json.load(mf)["evaluation"]
        cases = ev["d8_rare_is_cases"] if bk == "b4" else ev["rare_is_cases"]
        sus_vrfs = []
        for c in cases:
            p_ref = float(c.get("pf_pde", c["pf_sus"]))
            n_sus = float(c.get("sus_rollouts", 30000))
            sus_vrfs.append(p_ref * (1.0 - p_ref) / (n_sus * (float(c["se_sus"]) ** 2)))
        is_cert[lbl] = {
            "vrf_mean": float(cert["vrf_median"]["mean"]),
            "vrf_std": float(cert["vrf_median"]["std"]),
            "vrf_seeds": [float(v) for v in cert["vrf_median"]["per_seed"]],
            "ess_mean": float(cert["ess_mean_pct"]["mean"]),
            "sus_vrf_med": float(np.median(sus_vrfs)),
        }
    return out, is_cert, (min(lats), max(lats))


def _save_exact_width_figure(
    fig: plt.Figure,
    out_base: Path,
    min_edge_in: float = 0.012,
    min_pdf_pt: float = 2.0,
) -> tuple[str, str]:
    """Verify full-canvas containment via Matplotlib + PyMuPDF glyphs/paths + PNG edge check."""
    import fitz
    from matplotlib.transforms import Bbox

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_in, h_in = (float(v) for v in fig.get_size_inches())
    if abs(w_in - 6.50) >= 1e-6:
        raise RuntimeError(f"Expected 6.50 in figure width, got {w_in:.6f} in")

    inv_dpi = fig.dpi_scale_trans.inverted()
    bbs: list[Bbox] = []
    for leg in fig.legends:
        if leg.get_visible():
            bbs.append(leg.get_window_extent(renderer=renderer).transformed(inv_dpi))
    for art in fig.artists:
        if art.get_visible():
            bbs.append(art.get_window_extent(renderer=renderer).transformed(inv_dpi))
    for pat in fig.patches:
        if pat is not fig.patch and pat.get_visible():
            bbs.append(pat.get_window_extent(renderer=renderer).transformed(inv_dpi))
    for ax_i in fig.axes:
        if ax_i.axison:
            tb_ax = ax_i.get_tightbbox(renderer=renderer)
            if tb_ax is not None:
                bbs.append(tb_ax.transformed(inv_dpi))
        else:
            for txt in ax_i.texts:
                if txt.get_visible() and txt.get_text().strip():
                    bbs.append(txt.get_window_extent(renderer=renderer).transformed(inv_dpi))
            for pat in ax_i.patches:
                if pat is not ax_i.patch and pat.get_visible():
                    fc = pat.get_facecolor()
                    ec = pat.get_edgecolor()
                    if (len(fc) >= 4 and fc[3] > 0) or (len(ec) >= 4 and ec[3] > 0):
                        bbs.append(pat.get_window_extent(renderer=renderer).transformed(inv_dpi))

    tb = Bbox.union(bbs)
    if tb.x0 < min_edge_in or tb.y0 < min_edge_in or tb.x1 > (w_in - min_edge_in) or tb.y1 > (h_in - min_edge_in):
        raise RuntimeError(
            f"Figure content bbox ({tb.x0:.4f}, {tb.y0:.4f}, {tb.x1:.4f}, {tb.y1:.4f}) "
            f"violates {min_edge_in:.3f} in margin inside {w_in:.3f}x{h_in:.3f} in"
        )
    out_stem = out_base.parent / out_base.stem
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = f"{out_stem}.pdf"
    png_path = f"{out_stem}.png"
    fig.savefig(pdf_path, format="pdf", facecolor="white")
    fig.savefig(png_path, format="png", dpi=300, facecolor="white")

    # Verify actual exported PDF TrueType glyph and vector-path bounds via PyMuPDF
    with fitz.open(pdf_path) as doc:
        pg = doc[0]
        w_pt, h_pt = float(pg.rect.width), float(pg.rect.height)
        for b in pg.get_text("dict").get("blocks", []):
            for line_d in b.get("lines", []):
                for sp in line_d.get("spans", []):
                    sx0, sy0, sx1, sy1 = sp["bbox"]
                    if sx0 < min_pdf_pt or sy0 < min_pdf_pt or sx1 > (w_pt - min_pdf_pt) or sy1 > (h_pt - min_pdf_pt):
                        raise RuntimeError(
                            f"PDF glyph {sp.get('text')!r} bbox ({sx0:.2f}, {sy0:.2f}, {sx1:.2f}, {sy1:.2f}) "
                            f"violates {min_pdf_pt:.1f} pt margin inside {w_pt:.2f}x{h_pt:.2f} pt"
                        )
        for drw in pg.get_drawings():
            r = drw.get("rect")
            if r is None:
                continue
            if abs(r.x0) < 0.5 and abs(r.y0) < 0.5 and abs(r.x1 - w_pt) < 0.5 and abs(r.y1 - h_pt) < 0.5:
                continue
            if r.x0 < min_pdf_pt or r.y0 < min_pdf_pt or r.x1 > (w_pt - min_pdf_pt) or r.y1 > (h_pt - min_pdf_pt):
                raise RuntimeError(
                    f"PDF path bbox ({r.x0:.2f}, {r.y0:.2f}, {r.x1:.2f}, {r.y1:.2f}) "
                    f"violates {min_pdf_pt:.1f} pt margin inside {w_pt:.2f}x{h_pt:.2f} pt"
                )

    img_arr = plt.imread(png_path)[..., :3]
    if (
        np.min(img_arr[:2, :, :]) < 0.999
        or np.min(img_arr[-2:, :, :]) < 0.999
        or np.min(img_arr[:, :2, :]) < 0.999
        or np.min(img_arr[:, -2:, :]) < 0.999
    ):
        raise RuntimeError(f"PNG outer 2 px border contains non-white ink in {png_path}")

    return pdf_path, png_path


def _draw_port(ax: plt.Axes, x: float, y: float, color: str, zorder: int = 8) -> None:
    """Draw a white-filled colored port ring with a solid center pin at card terminals."""
    halo = mpatches.Circle((x, y), radius=0.42, fc="#FFFFFF", ec="none", alpha=0.85, zorder=zorder - 0.1)
    outer = mpatches.Circle((x, y), radius=0.34, fc="#FFFFFF", ec=color, lw=0.72, zorder=zorder)
    inner = mpatches.Circle((x, y), radius=0.13, fc=color, ec="none", zorder=zorder + 0.1)
    ax.add_patch(halo)
    ax.add_patch(outer)
    ax.add_patch(inner)


def _add_iso_bevel(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    dx: float = 0.22,
    dy: float = 0.22,
    top_fc: str = "#F0F7FF",
    side_fc: str = "#BFDBFE",
    ec: str = "#60A5FA",
    lw: float = 0.42,
    zorder: float = 3.6,
) -> None:
    """Draw subtle 3D isometric top and right depth bevel facets behind tensor slabs."""
    top_pts = [
        (x + 0.14, y + h),
        (x + 0.14 + dx, y + h + dy),
        (x + w + dx, y + h + dy),
        (x + w, y + h),
    ]
    side_pts = [
        (x + w, y + 0.14),
        (x + w + dx, y + 0.14 + dy),
        (x + w + dx, y + h + dy),
        (x + w, y + h),
    ]
    ax.add_patch(mpatches.Polygon(top_pts, closed=True, facecolor=top_fc, edgecolor=ec, linewidth=lw, joinstyle="round", zorder=zorder))
    ax.add_patch(mpatches.Polygon(side_pts, closed=True, facecolor=side_fc, edgecolor=ec, linewidth=lw, joinstyle="round", zorder=zorder))


def _add_feathered_shadow(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    rounding: float,
    zorder: float,
    scale: float = 1.0,
) -> None:
    """No-op for flat Swiss-editorial archival precision (zero SaaS drop shadows)."""
    del ax, x, y, w, h, rounding, zorder, scale


def _add_round_box(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "#FFFFFF",
    ec: str = C_EDGE,
    lw: float = 0.65,
    ls: str = "-",
    rounding: float = 0.35,
    shadow: bool = False,
    left_stripe: str | None = None,
    stripe_w: float = 0.42,
    zorder: int = 3,
    track_id: str | None = None,
    grad_lr: tuple[str, str] | None = None,
    grad_tb: tuple[str, str] | None = None,
    inset_border: bool = False,
) -> mpatches.FancyBboxPatch:
    """Draw a crisp Swiss architectural plate with optional gradient fill, inset bezel, and accent stripe."""
    del shadow
    rounding = min(rounding, 0.16)
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)
    if grad_lr is not None:
        _fill_horizontal_gradient(ax, x, y, w, h, grad_lr[0], grad_lr[1], box, zorder=zorder + 0.15)
    elif grad_tb is not None:
        _fill_vertical_box_gradient(ax, x, y, w, h, grad_tb[0], grad_tb[1], box, zorder=zorder + 0.15)
    if inset_border:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x + 0.12, y + 0.12),
                w - 0.24,
                h - 0.24,
                boxstyle=f"round,pad=0.0,rounding_size={max(0.12, rounding - 0.10)}",
                facecolor="none",
                edgecolor=ec,
                linewidth=0.32,
                alpha=0.35,
                zorder=zorder + 0.5,
            )
        )
    if left_stripe is not None:
        st = mpatches.Rectangle((x, y), stripe_w, h, facecolor=left_stripe, edgecolor="none", zorder=zorder + 1)
        st.set_clip_path(box)
        ax.add_patch(st)
    if track_id is not None:
        box_records.append({"id": track_id, "patch": box})
    return box


def _fill_horizontal_gradient(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    left_hex: str,
    right_hex: str,
    clip_patch: mpatches.Patch,
    zorder: float = 2,
) -> None:
    """Fill a banner region with a smooth left-to-right RGB tint clipped to a card or column."""
    c_left = np.array(mcolors.to_rgb(left_hex))[None, None, :]
    c_right = np.array(mcolors.to_rgb(right_hex))[None, None, :]
    t = np.linspace(0.0, 1.0, 160)[None, :, None]
    rgb = np.broadcast_to(np.clip((1.0 - t) * c_left + t * c_right, 0.0, 1.0), (4, 160, 3)).copy()
    im = ax.imshow(
        rgb,
        extent=[x, x + w, y, y + h],
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=zorder,
    )
    im.set_clip_path(clip_patch)


def _fill_vertical_box_gradient(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    top_hex: str,
    bot_hex: str,
    clip_patch: mpatches.Patch,
    zorder: float = 2,
) -> None:
    """Fill a region with a smooth top-to-bottom RGB sheen clipped to a patch."""
    c_bot = np.array(mcolors.to_rgb(bot_hex))[None, None, :]
    c_top = np.array(mcolors.to_rgb(top_hex))[None, None, :]
    t = np.linspace(0.0, 1.0, 120)[:, None, None]
    rgb = np.broadcast_to(np.clip((1.0 - t) * c_bot + t * c_top, 0.0, 1.0), (120, 4, 3)).copy()
    im = ax.imshow(
        rgb,
        extent=[x, x + w, y, y + h],
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=zorder,
    )
    im.set_clip_path(clip_patch)


def _halo_rounded_conduit(
    ax: plt.Axes,
    pts: list[tuple[float, float]],
    color: str,
    lw: float = 1.08,
    ls: str = "-",
    radius: float = 0.75,
    zorder: float = 5,
    halo_extra: float = 1.32,
) -> mpatches.PathPatch:
    """Draw a smooth Bezier-filleted polyline conduit with a white underlay studio halo."""
    arr = [np.asarray(pt, dtype=float) for pt in pts]
    verts: list[tuple[float, float]] = [(float(arr[0][0]), float(arr[0][1]))]
    codes: list[int] = [int(MPath.MOVETO)]
    for i in range(1, len(arr) - 1):
        p_prev, p_curr, p_next = arr[i - 1], arr[i], arr[i + 1]
        v_in = p_curr - p_prev
        v_out = p_next - p_curr
        d_in = float(np.linalg.norm(v_in))
        d_out = float(np.linalg.norm(v_out))
        if d_in < 1e-9 or d_out < 1e-9:
            verts.append((float(p_curr[0]), float(p_curr[1])))
            codes.append(int(MPath.LINETO))
            continue
        r_eff = min(radius, 0.45 * d_in, 0.45 * d_out)
        q0 = p_curr - r_eff * (v_in / d_in)
        q1 = p_curr + r_eff * (v_out / d_out)
        verts.append((float(q0[0]), float(q0[1])))
        codes.append(int(MPath.LINETO))
        verts.append((float(p_curr[0]), float(p_curr[1])))
        codes.append(int(MPath.CURVE3))
        verts.append((float(q1[0]), float(q1[1])))
        codes.append(int(MPath.CURVE3))
    verts.append((float(arr[-1][0]), float(arr[-1][1])))
    codes.append(int(MPath.LINETO))
    path = MPath(verts, codes)
    patch = mpatches.PathPatch(
        path,
        facecolor="none",
        edgecolor=color,
        linewidth=lw,
        linestyle=ls,
        capstyle="round",
        joinstyle="round",
        zorder=zorder,
    )
    patch.set_path_effects([pe.Stroke(linewidth=lw + halo_extra, foreground="white"), pe.Normal()])
    ax.add_patch(patch)
    return patch


def _add_stage_column(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
    x: float,
    y: float,
    w: float,
    h: float,
    numeral: str,
    title: str,
    accent: str,
    track_id: str,
) -> None:
    """Draw a crisp Swiss architectural Stage column with header banner and Tufte rule."""
    hdr_h = 3.55
    outer = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor=C_BG_SUBTLE,
        edgecolor="#DCE4EC",
        linewidth=0.48,
        zorder=1,
    )
    ax.add_patch(outer)
    box_records.append({"id": track_id, "patch": outer})

    body_top, body_bot = STAGE_BODY_GRADS.get(accent, ("#F8FAFC", "#FFFFFF"))
    _fill_vertical_box_gradient(
        ax,
        x + 0.05,
        y + 0.05,
        w - 0.10,
        h - hdr_h - 0.05,
        body_top,
        body_bot,
        outer,
        zorder=1.5,
    )

    left_hex, right_hex = STAGE_HDR_GRADS.get(accent, ("#F1F5F9", "#F8FAFC"))
    _fill_horizontal_gradient(
        ax,
        x + 0.05,
        y + h - hdr_h,
        w - 0.10,
        hdr_h - 0.05,
        left_hex,
        right_hex,
        outer,
        zorder=2,
    )
    ax.plot(
        [x + 0.10, x + w - 0.10],
        [y + h - hdr_h, y + h - hdr_h],
        color=accent,
        lw=1.25,
        ls="-",
        zorder=3,
    )
    if accent == C_TEAL:
        ax.plot(
            [x + 0.10, x + w - 0.10],
            [y + h - hdr_h - 0.18, y + h - hdr_h - 0.18],
            color="#B68329",
            lw=0.45,
            ls="-",
            alpha=0.82,
            zorder=3.1,
        )

    badge_w, badge_h = 2.45, 2.25
    badge_x = x + 0.90
    badge_y = y + h - hdr_h + (hdr_h - badge_h) * 0.5
    badge_id = f"{track_id}_badge"
    _add_round_box(
        ax,
        box_records,
        badge_x,
        badge_y,
        badge_w,
        badge_h,
        fc="#FFFFFF",
        ec=accent,
        lw=0.72,
        rounding=0.14,
        shadow=False,
        zorder=4,
        track_id=badge_id,
        grad_tb=("#FFFFFF", STAGE_HDR_FILLS.get(accent, "#F1F5F9")),
    )
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (badge_x + 0.13, badge_y + 0.13),
            badge_w - 0.26,
            badge_h - 0.26,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor="none",
            edgecolor="#B68329" if accent == C_TEAL else accent,
            linewidth=0.38,
            alpha=0.58 if accent == C_TEAL else 0.40,
            zorder=4.5,
        )
    )
    ax.plot(
        [badge_x + 0.35, badge_x + badge_w - 0.35],
        [badge_y + badge_h - 0.12, badge_y + badge_h - 0.12],
        color="#FFFFFF",
        lw=0.55,
        ls="-",
        alpha=0.85,
        zorder=4.6,
    )
    ax.plot(
        [x + 0.65, x + w - 0.65],
        [y + h - 0.16, y + h - 0.16],
        color="#FFFFFF",
        lw=0.65,
        ls="-",
        zorder=3,
    )
    _add_text(
        ax,
        text_records,
        badge_x + badge_w * 0.5,
        badge_y + badge_h * 0.5,
        numeral,
        fontsize=6.1,
        parent_box=badge_id,
    )

    title_x0 = badge_x + badge_w + 0.45
    title_w = x + w - title_x0 - 0.35
    title_box = mpatches.Rectangle(
        (title_x0, y + h - hdr_h),
        title_w,
        hdr_h,
        facecolor="none",
        edgecolor="none",
        zorder=0,
    )
    ax.add_patch(title_box)
    title_id = f"{track_id}_hdr_title"
    box_records.append({"id": title_id, "patch": title_box})
    _add_text(
        ax,
        text_records,
        title_x0 + title_w * 0.5,
        y + h - hdr_h * 0.5,
        title,
        fontsize=6.6,
        parent_box=title_id,
    )


def _add_sculpted_card(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    ec: str,
    track_id: str,
    title_fs: float = 5.2,
    hdr_h: float = 2.45,
) -> None:
    """Draw a crisp architectural module card with horizontal-gradient header band, left accent bar, and hairline divider."""
    card = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.14",
        facecolor="#FFFFFF",
        edgecolor=ec,
        linewidth=0.58,
        zorder=2,
    )
    ax.add_patch(card)
    box_records.append({"id": track_id, "patch": card})

    left_hex, right_hex = CARD_HDR_GRADS.get(ec, ("#F1F5F9", "#F8FAFC"))
    _fill_horizontal_gradient(
        ax,
        x + 0.06,
        y + h - hdr_h,
        w - 0.12,
        hdr_h - 0.06,
        left_hex,
        right_hex,
        card,
        zorder=3,
    )
    stripe = mpatches.Rectangle(
        (x, y + h - hdr_h),
        0.38,
        hdr_h,
        facecolor=ec,
        edgecolor="none",
        zorder=4,
    )
    stripe.set_clip_path(card)
    ax.add_patch(stripe)
    ax.plot([x + 0.10, x + w - 0.10], [y + h - hdr_h, y + h - hdr_h], color=C_HAIR, lw=0.48, ls="-", zorder=4)

    hdr_bounds = mpatches.Rectangle(
        (x + 0.44, y + h - hdr_h),
        w - 0.50,
        hdr_h,
        facecolor="none",
        edgecolor="none",
        zorder=0,
    )
    ax.add_patch(hdr_bounds)
    hdr_id = f"{track_id}_hdr"
    box_records.append({"id": hdr_id, "patch": hdr_bounds})
    _add_text(
        ax,
        text_records,
        x + 0.44 + (w - 0.50) * 0.5,
        y + h - hdr_h * 0.5,
        title,
        fontsize=title_fs,
        parent_box=hdr_id,
    )


def _add_text(
    ax: plt.Axes,
    text_records: list[dict[str, Any]],
    x: float,
    y: float,
    s: str,
    fontsize: float = 5.5,
    ha: str = "center",
    va: str = "center",
    zorder: int = 8,
    parent_box: str | None = None,
    linespacing: float = 1.15,
) -> plt.Text:
    """Place Times New Roman pure-black label registered for overlap checks."""
    txt = ax.text(
        x,
        y,
        s,
        fontsize=fontsize,
        fontweight="normal",
        fontfamily="Times New Roman",
        color=C_INK,
        ha=ha,
        va=va,
        linespacing=linespacing,
        zorder=zorder,
    )
    text_records.append({"text": txt, "parent_box": parent_box, "label": s})
    return txt


def _add_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = C_SLATE,
    lw: float = 0.90,
    ls: str = "-",
    rad: float = 0.0,
    ms: float = 6.2,
    zorder: int = 6,
) -> mpatches.FancyArrowPatch:
    arr = mpatches.FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def _draw_operator_node(
    ax: plt.Axes,
    cx: float,
    cy: float,
    radius: float,
    ec: str,
    kind: str = "plus",
    zorder: int = 7,
) -> None:
    """Draw a circular operator node with soft drop shadow, inner ring, and crisp vector '+' or 'x'."""
    sh = mpatches.Circle((cx + 0.09, cy - 0.09), radius=radius, fc="#475569", ec="none", alpha=0.14, zorder=zorder - 0.2)
    circ = mpatches.Circle((cx, cy), radius=radius, fc="#FFFFFF", ec=ec, lw=0.72, zorder=zorder)
    ring = mpatches.Circle((cx, cy), radius=radius * 0.78, fc="none", ec=ec, lw=0.38, alpha=0.24, zorder=zorder + 0.4)
    ax.add_patch(sh)
    ax.add_patch(circ)
    ax.add_patch(ring)
    r_in = radius * 0.52
    if kind == "plus":
        ax.plot([cx - r_in, cx + r_in], [cy, cy], color=ec, lw=0.78, ls="-", zorder=zorder + 1)
        ax.plot([cx, cx], [cy - r_in, cy + r_in], color=ec, lw=0.78, ls="-", zorder=zorder + 1)
    else:
        r_d = r_in * 0.85
        ax.plot([cx - r_d, cx + r_d], [cy - r_d, cy + r_d], color=ec, lw=0.72, ls="-", zorder=zorder + 1)
        ax.plot([cx - r_d, cx + r_d], [cy + r_d, cy - r_d], color=ec, lw=0.72, ls="-", zorder=zorder + 1)


def _halo_line(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    lw: float = 1.25,
    ls: str = "-",
    zorder: int = 5,
    halo_extra: float = 1.15,
) -> list[plt.Line2D]:
    """Plot a curve with a pure white studio underlay halo inside diagram panels."""
    line, = ax.plot(x, y, color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="round")
    line.set_path_effects([pe.Stroke(linewidth=lw + halo_extra, foreground="white"), pe.Normal()])
    return [line]


def _add_plot_well(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    fc: str = "#FAFCFF",
    ec: str = "#E2E8F0",
    lw: float = 0.48,
    rounding: float = 0.28,
    zorder: int = 2,
) -> mpatches.FancyBboxPatch:
    """Draw a subtle recessed studio plot well inside a white architectural card."""
    well = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(well)
    _fill_vertical_box_gradient(ax, x, y, w, h, "#F3F7FC", "#FFFFFF", well, zorder=zorder + 0.1)
    ax.plot(
        [x + rounding, x + w - rounding],
        [y + h - 0.09, y + h - 0.09],
        color="#CBD5E1",
        lw=0.42,
        ls="-",
        alpha=0.65,
        zorder=zorder + 0.2,
    )
    return well


def _fill_vertical_gradient(
    ax: plt.Axes,
    x: np.ndarray,
    y_base: float,
    y_top: np.ndarray,
    color_hex: str,
    alpha_top: float = 0.38,
    alpha_bot: float = 0.03,
    zorder: int = 3,
) -> None:
    """Fill area under a 1D curve with a smooth polygon-clipped vertical RGBA gradient."""
    rgb = mcolors.to_rgb(color_hex)
    alphas = np.linspace(alpha_bot, alpha_top, 160)[:, None]
    grad = np.empty((160, 4, 4), dtype=float)
    grad[..., :3] = rgb
    grad[..., 3] = alphas
    y_max = max(float(np.max(y_top)), y_base + 1e-4)
    im = ax.imshow(
        grad,
        extent=[float(x[0]), float(x[-1]), float(y_base), y_max + 1e-4],
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=zorder,
    )
    poly_pts = np.column_stack([x, y_top])
    poly_pts = np.vstack([poly_pts, [float(x[-1]), float(y_base)], [float(x[0]), float(y_base)]])
    poly = mpatches.Polygon(poly_pts, closed=True, facecolor="none", edgecolor="none", zorder=zorder)
    ax.add_patch(poly)
    im.set_clip_path(poly)


def _fill_between_curves_gradient(
    ax: plt.Axes,
    x: np.ndarray,
    y_low: np.ndarray,
    y_high: np.ndarray,
    color_hex: str,
    alpha_top: float = 0.34,
    alpha_bot: float = 0.05,
    zorder: int = 3,
) -> None:
    """Fill area between two 1D curves with a polygon-clipped vertical RGBA gradient."""
    rgb = mcolors.to_rgb(color_hex)
    alphas = np.linspace(alpha_bot, alpha_top, 160)[:, None]
    grad = np.empty((160, 4, 4), dtype=float)
    grad[..., :3] = rgb
    grad[..., 3] = alphas
    y_min = float(np.min(y_low))
    y_max = max(float(np.max(y_high)), y_min + 1e-4)
    im = ax.imshow(
        grad,
        extent=[float(x[0]), float(x[-1]), y_min, y_max],
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=zorder,
    )
    poly_pts = np.vstack([np.column_stack([x, y_low]), np.column_stack([x[::-1], y_high[::-1]])])
    poly = mpatches.Polygon(poly_pts, closed=True, facecolor="none", edgecolor="none", zorder=zorder)
    ax.add_patch(poly)
    im.set_clip_path(poly)


def _fill_radial_ellipse_gradient(
    ax: plt.Axes,
    cx: float,
    cy: float,
    width: float,
    height: float,
    angle: float,
    inner_hex: str = "#BFDBFE",
    outer_hex: str = "#EFF6FF",
    zorder: int = 3,
) -> mpatches.Ellipse:
    """Draw a softly shaded tilted covariance ellipse with a continuous radial tint."""
    th = np.deg2rad(-angle)
    half = max(width, height) * 0.55
    gx = np.linspace(-half, half, 160)
    gy = np.linspace(-half, half, 160)
    xx, yy = np.meshgrid(gx, gy)
    xr = xx * np.cos(th) - yy * np.sin(th)
    yr = xx * np.sin(th) + yy * np.cos(th)
    r2 = np.clip((xr / (width * 0.5)) ** 2 + (yr / (height * 0.5)) ** 2, 0.0, 1.0)
    w_in = np.exp(-2.2 * r2)[..., None]
    c_in = np.array(mcolors.to_rgb(inner_hex))[None, None, :]
    c_out = np.array(mcolors.to_rgb(outer_hex))[None, None, :]
    rgb_grid = np.clip(w_in * c_in + (1.0 - w_in) * c_out, 0.0, 1.0)
    ell = mpatches.Ellipse((cx, cy), width=width, height=height, angle=angle, fc="none", ec=C_BLUE, lw=0.72, zorder=zorder + 1)
    ax.add_patch(ell)
    im = ax.imshow(
        rgb_grid,
        extent=[cx - half, cx + half, cy - half, cy + half],
        origin="lower",
        aspect="auto",
        interpolation="bicubic",
        zorder=zorder,
    )
    im.set_clip_path(ell)
    return ell


def _draw_stage1_conditioning(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
    x_prof: np.ndarray,
    v_exact: np.ndarray,
    pf_exact: np.ndarray,
) -> None:
    """Stage I (x: 0.75..26.80, y: 8.4..66.0): Cole-Hopf branch & SplitPirateTrunk."""
    _add_stage_column(
        ax,
        box_records,
        text_records,
        0.75,
        8.4,
        26.05,
        57.6,
        numeral="I",
        title="Multiscale Conditioning",
        accent=C_BLUE,
        track_id="s1_outer",
    )

    # Module 1a: Cole-Hopf & Tapered Branch MLP (x: 1.55..26.00, y: 42.9..61.6)
    _add_sculpted_card(
        ax,
        box_records,
        text_records,
        1.55,
        42.9,
        24.45,
        18.7,
        r"1a. Cole–Hopf & Branch MLP ($\tilde{\boldsymbol{\xi}}\in\mathbb{R}^4$)",
        ec=C_BLUE,
        track_id="s1_branch",
        title_fs=5.10,
    )

    # Top studio plot well: B1 Cole-Hopf gradient rescue curve
    _add_plot_well(ax, 2.25, 50.30, 23.05, 8.15, zorder=2)
    xm = 2.85 + (x_prof - float(x_prof.min())) / max(float(x_prof.max() - x_prof.min()), 1e-9) * 18.7
    yb = 51.0
    vh = 4.25
    v_norm = np.clip(v_exact / max(float(np.max(v_exact)), 1e-9), 0.0, 1.0)
    x_wall = 2.85 + (-0.60 - float(x_prof.min())) / max(float(x_prof.max() - x_prof.min()), 1e-9) * 18.7
    ax.add_patch(mpatches.Rectangle((2.85, yb), x_wall - 2.85, vh + 0.5, fc=fu.TAIL_BAND_COLOR, ec="none", zorder=2.5))
    ax.add_patch(mpatches.Rectangle((2.85, yb + vh + 0.36), x_wall - 2.85, 0.14, fc=C_BLUE, ec="none", alpha=0.45, zorder=3.2))
    ax.plot([x_wall, x_wall], [yb, yb + vh + 0.5], color="#94A3B8", lw=0.55, ls=":", zorder=3)
    for y_ref_1a in (yb + vh * 0.5, yb + vh):
        ax.plot([2.85, 21.95], [y_ref_1a, y_ref_1a], color=C_HAIR, lw=0.38, ls=":", zorder=2.6)
    ax.plot([2.75, 21.95], [yb, yb], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    ax.plot([2.75, 2.75], [yb, yb + vh + 0.5], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    for ty_axis in (yb, yb + vh):
        ax.plot([2.52, 2.75], [ty_axis, ty_axis], color=C_EDGE, lw=0.45, ls="-", zorder=3)
    for tx in np.linspace(2.85, 21.55, 4):
        ax.plot([tx, tx], [yb, yb - 0.26], color=C_EDGE, lw=0.45, ls="-", zorder=3)
    _fill_vertical_gradient(ax, xm, yb, yb + vh * v_norm, C_BLUE, alpha_top=0.38, alpha_bot=0.03, zorder=3)
    _fill_vertical_gradient(ax, xm, yb, yb + vh * pf_exact, C_ORANGE, alpha_top=0.22, alpha_bot=0.02, zorder=3.4)
    _halo_line(ax, xm, yb + vh * v_norm, color=C_BLUE, lw=1.25, ls="-", zorder=5)
    ax.plot(xm, yb + vh * pf_exact, color=C_ORANGE, lw=0.95, ls="--", zorder=5)
    ax.scatter([xm[0]], [yb + vh * v_norm[0]], s=24, fc="#DBEAFE", ec="none", alpha=0.75, zorder=6.5)
    ax.scatter([xm[0]], [yb + vh * v_norm[0]], s=12, fc="#FFFFFF", ec=C_BLUE, lw=0.75, zorder=7)
    ax.scatter([xm[-1]], [yb], s=22, fc="#E2E8F0", ec="none", alpha=0.75, zorder=6.5)
    ax.scatter([xm[-1]], [yb], s=11, color=C_INK, edgecolors="white", lw=0.45, zorder=7)
    # Vertical double-arrow anchoring O(1) Cole-Hopf lift above flat P_f ~ 1e-5 floor
    idx_b = int(np.argmin(np.abs(xm - 4.10)))
    ax.annotate(
        "",
        xy=(4.10, float(yb + vh * v_norm[idx_b]) - 0.15),
        xytext=(4.10, yb + 0.15),
        arrowprops={"arrowstyle": "<->", "color": "#08274B", "lw": 0.55, "shrinkA": 0, "shrinkB": 0},
        zorder=6,
    )
    # Dark-sapphire tangent slope vector cue contrasting with flat P_f ~ 1e-5
    idx_t0 = int(np.argmin(np.abs(x_prof - (-0.82))))
    idx_t1 = int(np.argmin(np.abs(x_prof - (-0.54))))
    _add_arrow(
        ax,
        (float(xm[idx_t0]) - 0.1, float(yb + vh * v_norm[idx_t0]) + 0.42),
        (float(xm[idx_t1]) + 0.35, float(yb + vh * v_norm[idx_t1]) + 0.30),
        color="#08274B", lw=0.82, ms=4.2, zorder=7,
    )
    dv_basin = np.abs(np.gradient(v_exact, x_prof))
    dp_basin = np.abs(np.gradient(pf_exact, x_prof))
    mask_basin = (x_prof >= -1.2) & (x_prof <= -0.6)
    grad_ratio = float(np.median(dv_basin[mask_basin]) / max(float(np.median(dp_basin[mask_basin])), 1e-12))

    _add_text(ax, text_records, 8.85, 57.20, r"$V = -\varepsilon\log P_f \sim \mathcal{O}(1)$", fontsize=4.60, parent_box="s1_branch")
    _add_round_box(
        ax, box_records, 17.40, 55.90, 7.35, 2.00,
        fc="#FFFFFF", ec=C_BLUE, lw=0.50, rounding=0.25, shadow=True, zorder=6, track_id="s1_grad_pill",
        grad_lr=("#E5F0FF", "#F8FBFF"), inset_border=True,
    )
    _add_text(ax, text_records, 21.08, 56.90, rf"${grad_ratio / 1e3:.1f}{{\times}}10^3{{\times}}\;|\nabla_x|$", fontsize=3.95, parent_box="s1_grad_pill")
    _add_text(ax, text_records, 9.6, 52.4, r"$P_f \approx 10^{-5}$ (flat)", fontsize=4.60, parent_box="s1_branch")
    _add_text(ax, text_records, 23.75, 51.3, r"$\partial D$", fontsize=4.70, parent_box="s1_branch")

    # Hairline divider above neural MLP & two-tier latent register
    ax.plot([2.45, 24.95], [49.75, 49.75], color=C_HAIR, lw=0.50, ls="-", zorder=3)

    # Parameter input pill
    _add_round_box(
        ax, box_records, 2.15, 45.2, 2.35, 2.45,
        fc="#F1F5F9", ec=C_SLATE, lw=0.58, rounding=0.30, shadow=True, zorder=4, track_id="s1_xi_in",
        grad_tb=("#FFFFFF", "#E8EEF5"),
    )
    _add_text(ax, text_records, 3.32, 46.42, r"$\tilde{\boldsymbol{\xi}}$", fontsize=4.75, parent_box="s1_xi_in")

    # Miniature 3-layer MLP node-link graph (83 x 83 x 83) inside layer capsules
    mlp_cols = [
        (5.90, [44.85, 46.50, 48.15], 44.32, 4.35, "#F8FAFC", "#CBD5E1"),
        (7.45, [44.68, 45.90, 47.12, 48.34], 44.22, 4.55, "#EFF6FF", "#93C5FD"),
        (9.00, [44.68, 45.90, 47.12, 48.34], 44.22, 4.55, "#DBEAFE", "#60A5FA"),
    ]
    for x_c, _, cy_c, ch_c, fc_c, ec_c in mlp_cols:
        ax.add_patch(
            mpatches.FancyBboxPatch(
                (x_c - 0.42, cy_c), 0.84, ch_c,
                boxstyle="round,pad=0.0,rounding_size=0.32",
                facecolor=fc_c, edgecolor=ec_c, linewidth=0.45, zorder=3,
            )
        )
        ax.plot(
            [x_c - 0.24, x_c + 0.24],
            [cy_c + ch_c - 0.12, cy_c + ch_c - 0.12],
            color="#FFFFFF", lw=0.40, ls="-", alpha=0.80, zorder=3.3,
        )
    _add_arrow(ax, (4.50, 46.42), (5.44, 46.42), color=C_SLATE, lw=0.65, ms=3.8, zorder=4)
    for c_i in range(len(mlp_cols) - 1):
        x_a, ys_a = mlp_cols[c_i][0], mlp_cols[c_i][1]
        x_b, ys_b = mlp_cols[c_i + 1][0], mlp_cols[c_i + 1][1]
        for ya in ys_a:
            for yb_n in ys_b:
                is_spine = abs(ya - yb_n) < 0.75
                ax.plot(
                    [x_a, x_b], [ya, yb_n],
                    color=C_BLUE if is_spine else "#94A3B8",
                    lw=0.45 if is_spine else 0.30,
                    ls="-",
                    alpha=0.55 if is_spine else 0.52,
                    zorder=3.6 if is_spine else 3.4,
                )
    node_fills = ["#FFFFFF", "#DCE7F5", "#BFDBFE"]
    for c_i, (x_n, ys_n, _, _, _, _) in enumerate(mlp_cols):
        fc_n = node_fills[c_i]
        ec_n = C_SLATE if c_i == 0 else C_BLUE
        ax.scatter([x_n] * len(ys_n), ys_n, s=10.5, fc=fc_n, ec=ec_n, lw=0.55, zorder=5)
        ax.scatter(
            [x_n - 0.08] * len(ys_n),
            [yn + 0.08 for yn in ys_n],
            s=1.6, fc="#FFFFFF", ec="none", alpha=0.85, zorder=5.4,
        )

    # Bifurcating output manifold splitting into Head params (top) & Gate contexts (bottom)
    _halo_rounded_conduit(
        ax,
        [(9.42, 46.50), (10.05, 46.50), (10.05, 47.70), (10.55, 47.70)],
        color=C_TEAL, lw=0.72, ls="-", radius=0.30, zorder=4, halo_extra=0.55,
    )
    _halo_rounded_conduit(
        ax,
        [(9.42, 46.50), (10.05, 46.50), (10.05, 44.80), (10.55, 44.80)],
        color=C_BLUE, lw=0.72, ls="-", radius=0.30, zorder=4, halo_extra=0.55,
    )
    ax.scatter([10.05], [46.50], s=9, fc="#FFFFFF", ec=C_SLATE, lw=0.55, zorder=6)
    _add_arrow(ax, (10.35, 47.70), (10.95, 47.70), color=C_TEAL, lw=0.72, ms=4.2)
    _add_arrow(ax, (10.35, 44.80), (10.95, 44.80), color=C_BLUE, lw=0.72, ms=4.2)
    _add_text(ax, text_records, 7.45, 43.62, r"$83^3$ MLP", fontsize=3.95, parent_box="s1_branch")

    # Two-tier color-coded latent register separating head parameters from gate contexts
    _add_round_box(
        ax, box_records, 11.0, 46.55, 14.1, 2.30,
        fc="#ECFDF5", ec=C_TEAL, lw=0.58, rounding=0.28, shadow=True, left_stripe=C_TEAL, stripe_w=0.28, zorder=4, track_id="s1_reg_head",
        grad_lr=("#DFF9ED", "#F7FEFB"),
    )
    _add_text(
        ax, text_records, 18.18, 47.70,
        r"$\mathbf{b}\!\in\!\mathbb{R}^{64},\;\mathbf{b}_0,\boldsymbol{\ell}\!\in\!\mathbb{R}^4$",
        fontsize=4.20, parent_box="s1_reg_head",
    )
    _add_round_box(
        ax, box_records, 11.0, 43.65, 14.1, 2.30,
        fc="#EFF6FF", ec=C_BLUE, lw=0.58, rounding=0.28, shadow=True, left_stripe=C_BLUE, stripe_w=0.28, zorder=4, track_id="s1_reg_gate",
        grad_lr=("#E2EEFF", "#F7FBFF"),
    )
    _add_text(
        ax, text_records, 18.18, 44.80,
        r"gates $\mathbf{c}_u,\mathbf{c}_v \in \mathbb{R}^{76}$",
        fontsize=4.20, parent_box="s1_reg_gate",
    )

    # Explicit intra-Stage-I gate conditioning tap (c_u, c_v) -> 1b with terminal ports
    _draw_port(ax, 18.05, 43.65, C_BLUE, zorder=8)
    _add_arrow(ax, (18.05, 43.35), (18.05, 40.35), color=C_BLUE, lw=0.88, ms=5.2)
    _draw_port(ax, 18.05, 40.00, C_BLUE, zorder=8)
    _add_text(ax, text_records, 14.2, 41.48, r"gate tap", fontsize=4.35, parent_box="s1_outer")

    # Module 1b: SplitPirateTrunk (x: 1.55..26.00, y: 9.3..40.0)
    _add_sculpted_card(
        ax,
        box_records,
        text_records,
        1.55,
        9.3,
        24.45,
        30.7,
        r"1b. SplitPirateTrunk ($w=76$, 2 blocks)",
        ec=C_SLATE,
        track_id="s1_trunk",
        title_fs=5.10,
    )
    _add_round_box(
        ax, box_records, 2.30, 34.3, 22.9, 2.45,
        fc="#F8FAFC", ec=C_HAIR, lw=0.55, rounding=0.28, zorder=3, track_id="s1_z_pill",
        grad_lr=("#F1F5F9", "#FFFFFF"),
    )
    _add_text(
        ax, text_records, 13.75, 35.52,
        r"$\mathbf{z} = [\tilde{x},\,\psi_{\partial D},\,\psi_{\partial D}/\sqrt{\varepsilon},\,r_\perp^2,\,t/T,\,\log t,\,t_{\min}/t]$",
        fontsize=4.50, parent_box="s1_z_pill",
    )

    # Twin recessed split-basis tiles
    well_tanh = _add_plot_well(ax, 2.30, 23.90, 11.05, 9.55, zorder=2)
    top_bar_tanh = mpatches.Rectangle((2.30, 23.90 + 9.55 - 0.22), 11.05, 0.22, facecolor=C_BLUE, edgecolor="none", alpha=0.85, zorder=2.6)
    top_bar_tanh.set_clip_path(well_tanh)
    ax.add_patch(top_bar_tanh)
    well_rff = _add_plot_well(ax, 14.15, 23.90, 11.05, 9.55, zorder=2)
    top_bar_rff = mpatches.Rectangle((14.15, 23.90 + 9.55 - 0.22), 11.05, 0.22, facecolor=C_TEAL, edgecolor="none", alpha=0.85, zorder=2.6)
    top_bar_rff.set_clip_path(well_rff)
    ax.add_patch(top_bar_rff)

    # Left channel: 44 monotone tanh with zero-axis + center-axis hairlines and soft fill
    ax.plot([3.05, 12.55], [28.55, 28.55], color=C_HAIR, lw=0.48, ls=":", zorder=2.5)
    ax.plot([7.80, 7.80], [26.25, 30.95], color=C_HAIR, lw=0.42, ls=":", zorder=2.4)
    xs_u = np.linspace(-1.0, 1.0, 45)
    xt_tanh = 3.05 + (xs_u + 1.0) / 2.0 * 9.5
    _fill_vertical_gradient(ax, xt_tanh, 26.75, 28.55 + 1.80 * np.tanh(3.2 * xs_u), C_BLUE, alpha_top=0.20, alpha_bot=0.02, zorder=2.8)
    for shift, alp, lstyle, lw_u in [(-0.28, 0.55, "--", 0.65), (0.0, 1.0, "-", 1.15), (0.28, 0.55, ":", 0.65)]:
        ym_u = 28.55 + 1.80 * np.tanh(3.2 * (xs_u - shift))
        if alp == 1.0:
            _halo_line(ax, xt_tanh, ym_u, color=C_BLUE, lw=lw_u, ls=lstyle, zorder=5)
        else:
            ax.plot(xt_tanh, ym_u, color=C_BLUE, lw=lw_u, ls=lstyle, alpha=alp, zorder=4)
    _add_text(ax, text_records, 7.82, 32.2, r"44 monotone $\tanh$", fontsize=4.60, parent_box="s1_trunk")
    _add_text(ax, text_records, 7.82, 24.8, r"$\sqrt{8/\max(8,d)}$ scale", fontsize=4.40, parent_box="s1_trunk")

    # Right channel: 16 macro RFF (masked B_ff[:,:d]=0) + ghost muted high-frequency mode & wave envelope fill
    ax.plot([14.95, 24.45], [28.55, 28.55], color=C_HAIR, lw=0.48, ls=":", zorder=2.5)
    ax.plot([19.70, 19.70], [26.25, 30.95], color=C_HAIR, lw=0.42, ls=":", zorder=2.4)
    xr_u = np.linspace(0.0, 1.0, 60)
    xt_rff = 14.95 + xr_u * 9.5
    ym_rff = 28.55 + 1.45 * np.sin(3.0 * np.pi * xr_u)
    _fill_between_curves_gradient(ax, xt_rff, np.minimum(28.55, ym_rff), np.maximum(28.55, ym_rff), C_TEAL, alpha_top=0.22, alpha_bot=0.03, zorder=2.8)
    ax.plot(xt_rff, 28.55 + 0.70 * np.sin(9.0 * np.pi * xr_u), color="#94A3B8", lw=0.50, ls=":", alpha=0.38, zorder=3)
    _halo_line(ax, xt_rff, ym_rff, color=C_TEAL, lw=1.10, ls="-", zorder=5)
    ax.plot(xt_rff, 28.55 + 1.15 * np.cos(2.0 * np.pi * xr_u), color=C_BLUE, lw=0.75, ls="--", zorder=4)
    _add_text(ax, text_records, 19.68, 32.2, r"16 macro RFF", fontsize=4.60, parent_box="s1_trunk")
    _add_text(ax, text_records, 19.68, 24.8, r"$B_{\mathrm{ff},[:,:d]} = 0$", fontsize=4.60, parent_box="s1_trunk")

    # Converging orthogonal concatenation manifold -> Gated Residual Highway
    _halo_rounded_conduit(ax, [(7.82, 23.9), (7.82, 22.3), (13.07, 22.3)], color=C_BLUE, lw=0.78, ls="-", radius=0.45, zorder=4, halo_extra=0.70)
    _halo_rounded_conduit(ax, [(19.68, 23.9), (19.68, 22.3), (14.43, 22.3)], color=C_TEAL, lw=0.78, ls="-", radius=0.45, zorder=4, halo_extra=0.70)
    _draw_operator_node(ax, 13.75, 22.3, radius=0.68, ec=C_BLUE, kind="plus", zorder=7)
    _add_arrow(ax, (13.75, 21.55), (13.75, 20.75), color=C_BLUE, lw=0.80, ms=4.8)

    # Visual Gated Residual Highway circuit card (x: 2.30..25.20, y: 10.0..20.6)
    _add_round_box(
        ax, box_records, 2.30, 10.0, 22.9, 10.6,
        fc="#EFF6FF", ec=C_BLUE, lw=0.65, rounding=0.35, left_stripe=C_BLUE, stripe_w=0.36, zorder=3, track_id="s1_gate",
        grad_tb=("#EBF4FF", "#F8FBFF"),
    )
    _add_text(
        ax, text_records, 13.9, 19.65,
        r"Gated Residual Highway ($\ell=1,2$, $\alpha_\ell^{(0)}=0$)",
        fontsize=4.50, parent_box="s1_gate",
    )
    ax.plot([3.10, 24.65], [18.70, 18.70], color="#BFDBFE", lw=0.45, ls="-", alpha=0.78, zorder=3.5)

    # Miniature visual gate-residual circuit along y = 15.05 with high-clearance orthogonal bypass rail
    yc_g = 15.05
    ax.add_patch(mpatches.Circle((3.65, yc_g), radius=0.28, fc="#FFFFFF", ec=C_SLATE, lw=0.72, zorder=6))
    ax.add_patch(mpatches.Circle((3.65, yc_g), radius=0.10, fc=C_SLATE, ec="none", zorder=6.1))
    _add_arrow(ax, (3.96, yc_g), (5.15, yc_g), color=C_SLATE, lw=0.68, ms=3.6, zorder=5)
    _add_round_box(
        ax, box_records, 5.20, yc_g - 1.05, 2.80, 2.10,
        fc="#FFFFFF", ec=C_SLATE, lw=0.58, rounding=0.24, shadow=True, zorder=5, track_id="s1_g_f",
        grad_tb=("#FFFFFF", "#F1F5F9"),
    )
    _add_text(ax, text_records, 6.60, yc_g, r"$\mathbf{f}^{(\ell)}$", fontsize=4.45, parent_box="s1_g_f")

    _add_arrow(ax, (8.18, yc_g), (9.40, yc_g), color=C_BLUE, lw=0.68, ms=3.6, zorder=5)
    uv_box = _add_round_box(
        ax, box_records, 9.45, yc_g - 1.05, 4.20, 2.10,
        fc="#DBEAFE", ec=C_BLUE, lw=0.70, rounding=0.24, shadow=True, zorder=5, track_id="s1_g_uv",
        grad_tb=("#E4F0FF", "#C8E0FE"),
    )
    uv_top_bar = mpatches.Rectangle(
        (9.45, yc_g + 1.05 - 0.18), 4.20, 0.18,
        facecolor=C_BLUE, edgecolor="none", alpha=0.80, zorder=5.5,
    )
    uv_top_bar.set_clip_path(uv_box)
    ax.add_patch(uv_top_bar)
    _add_text(ax, text_records, 11.55, yc_g, r"$\mathbf{u},\,\mathbf{v}$", fontsize=4.45, parent_box="s1_g_uv")

    _add_arrow(ax, (13.84, yc_g), (15.05, yc_g), color=C_SLATE, lw=0.68, ms=3.6, zorder=5)
    _add_round_box(
        ax, box_records, 15.10, yc_g - 1.05, 3.25, 2.10,
        fc="#FFFFFF", ec=C_SLATE, lw=0.58, rounding=0.24, shadow=True, zorder=5, track_id="s1_g_w2",
        grad_tb=("#FFFFFF", "#F1F5F9"),
    )
    _add_text(ax, text_records, 16.725, yc_g, r"$W_{2,\ell}$", fontsize=4.35, parent_box="s1_g_w2")

    _add_arrow(ax, (18.54, yc_g), (19.98, yc_g), color=C_BLUE, lw=0.68, ms=3.6, zorder=5)
    _draw_operator_node(ax, 20.70, yc_g, radius=0.68, ec=C_BLUE, kind="plus", zorder=7)
    _add_arrow(ax, (21.42, yc_g), (22.85, yc_g), color=C_BLUE, lw=0.75, ms=4.5)
    _add_text(ax, text_records, 23.85, yc_g, r"$\boldsymbol{\tau}$", fontsize=4.85, parent_box="s1_gate")

    # Orthogonal Bezier-filleted adaptive residual bypass rail well above all boxes
    _halo_rounded_conduit(
        ax,
        [(3.65, yc_g + 0.28), (3.65, 17.75), (20.70, 17.75), (20.70, yc_g + 1.05)],
        color=C_BLUE, lw=0.76, ls="-", radius=0.42, zorder=6, halo_extra=0.75,
    )
    _add_arrow(ax, (20.70, yc_g + 1.28), (20.70, yc_g + 0.68), color=C_BLUE, lw=0.76, ms=4.2, zorder=6.5)

    _add_text(
        ax, text_records, 13.9, 12.45,
        r"$\mathbf{g}^{(\ell)} = \mathbf{f}^{(\ell)}\odot\mathbf{u}(\mathbf{c}_u) + (1{-}\mathbf{f}^{(\ell)})\odot\mathbf{v}(\mathbf{c}_v)$",
        fontsize=4.30, parent_box="s1_gate",
    )
    _add_text(
        ax, text_records, 13.9, 10.82,
        r"$\mathbf{h}^{(\ell)} = \alpha_\ell\tanh(W_{2,\ell}\mathbf{g}^{(\ell)}) + (1{-}\alpha_\ell)\mathbf{h}^{(\ell-1)} \mapsto \boldsymbol{\tau}$",
        fontsize=4.30, parent_box="s1_gate",
    )


def _draw_stage2_lse_stde(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
    stde_data: list[dict[str, float]],
) -> None:
    """Stage II (x: 30.75..70.25, y: 8.4..66.0): Shared-core 4-head LSE & real O(1) Split STDE scaling."""
    _add_stage_column(
        ax,
        box_records,
        text_records,
        30.75,
        8.4,
        39.50,
        57.6,
        numeral="II",
        title=r"Caustic-Aware LSE Operator & $\mathcal{O}(1)$ Split STDE",
        accent=C_TEAL,
        track_id="s2_outer",
    )

    # Module 2a: Shared-Core 4-Head Boltzmann LSE (x: 31.55..69.45, y: 34.6..61.6)
    _add_sculpted_card(
        ax,
        box_records,
        text_records,
        31.55,
        34.6,
        37.9,
        27.0,
        r"2a. Shared-Core 4-Head Boltzmann LSE ($\sim$74k params, $d \in [1, 50]$)",
        ec=C_TEAL,
        track_id="s2_lse",
        title_fs=5.20,
    )

    # Left half: Core (48) + 4 Heads -> explicit fusion wiring -> V_m pill & Hard BC
    _add_text(
        ax, text_records, 40.7, 57.3,
        r"$\boldsymbol{\tau}_{\mathrm{sh}}\in\mathbb{R}^{48} \oplus 4\text{ Heads }\boldsymbol{\tau}_{\mathrm{res},m}\in\mathbb{R}^4$",
        fontsize=4.50, parent_box="s2_lse",
    )
    _add_iso_bevel(ax, 32.7, 52.4, 7.0, 2.8, dx=0.24, dy=0.24, top_fc="#F0F7FF", side_fc="#BFDBFE", ec=C_BLUE, zorder=3.6)
    _add_round_box(
        ax, box_records, 32.7, 52.4, 7.0, 2.8,
        fc="#DCE7F5", ec=C_BLUE, lw=0.62, rounding=0.25, shadow=True, zorder=4, track_id="s2_core",
        grad_tb=("#EAF3FF", "#CDE1FA"),
    )
    for tx_slice in np.linspace(33.45, 38.95, 7):
        ax.plot([tx_slice, tx_slice], [52.44, 52.84], color="#93C5FD", lw=0.40, ls="-", zorder=5)
        ax.plot([tx_slice, tx_slice], [54.76, 55.16], color="#93C5FD", lw=0.40, ls="-", zorder=5)
    ax.plot([32.92, 39.48], [55.06, 55.06], color="#FFFFFF", lw=0.45, ls="-", alpha=0.85, zorder=5.2)
    _add_text(ax, text_records, 36.2, 53.8, r"Core (48)", fontsize=4.60, parent_box="s2_core")

    head_xs = []
    for idx_m in range(4):
        hx = 40.9 + idx_m * 1.98
        h_id = f"s2_head_{idx_m + 1}"
        _add_iso_bevel(ax, hx, 52.4, 1.56, 2.8, dx=0.18, dy=0.20, top_fc="#ECFDF5", side_fc="#A7F3D0", ec=C_TEAL, zorder=3.6)
        _add_round_box(
            ax, box_records, hx, 52.4, 1.56, 2.8,
            fc="#D1FAE5", ec=C_TEAL, lw=0.58, rounding=0.22, shadow=True, zorder=4, track_id=h_id,
            grad_tb=("#E4FCF1", "#BFF4DC"),
        )
        ax.plot([hx + 0.16, hx + 1.40], [55.06, 55.06], color="#FFFFFF", lw=0.45, ls="-", alpha=0.85, zorder=5.2)
        _add_text(ax, text_records, hx + 0.78, 53.8, str(idx_m + 1), fontsize=4.05, parent_box=h_id)
        head_xs.append(hx + 0.78)

    # Explicit fan-out collector lines fusing Core + 4 Heads via '+' node into V_m operator pill
    _halo_rounded_conduit(ax, [(36.2, 52.4), (36.2, 50.9), (40.22, 50.9)], color=C_BLUE, lw=0.74, ls="-", radius=0.38, zorder=3.8, halo_extra=0.60)
    for hx_c in head_xs:
        ax.plot([hx_c, hx_c], [52.4, 51.5], color=C_TEAL, lw=0.65, ls="-", zorder=3.6)
    ax.plot([head_xs[0], head_xs[-1]], [51.5, 51.5], color=C_TEAL, lw=0.65, ls="-", zorder=3.6)
    h_mid = 0.5 * (head_xs[0] + head_xs[-1])
    ax.scatter([h_mid], [51.5], s=8, fc="#FFFFFF", ec=C_TEAL, lw=0.55, zorder=6)
    _halo_rounded_conduit(ax, [(h_mid, 51.5), (h_mid, 50.9), (41.18, 50.9)], color=C_TEAL, lw=0.72, ls="-", radius=0.26, zorder=3.8, halo_extra=0.60)
    _draw_operator_node(ax, 40.7, 50.9, radius=0.46, ec=C_TEAL, kind="plus", zorder=7)
    _add_arrow(ax, (40.7, 50.42), (40.7, 49.3), color=C_TEAL, lw=0.78, ms=4.8)

    _add_round_box(
        ax, box_records, 32.45, 45.6, 16.5, 3.6,
        fc="#FFFFFF", ec=C_TEAL, lw=0.62, rounding=0.30, shadow=True, left_stripe=C_TEAL, stripe_w=0.32, zorder=4, track_id="s2_sheet_box",
        grad_lr=("#F0FCF7", "#FFFFFF"),
    )
    _add_text(
        ax, text_records, 40.85, 47.4,
        r"$V_m = \psi_{\partial D}(x)\,\mathrm{softplus}(\langle\mathbf{b}_m,\boldsymbol{\tau}_m\rangle{+}b_{0,m}{+}s_0)$",
        fontsize=4.15, parent_box="s2_sheet_box",
    )
    _add_round_box(
        ax, box_records, 32.45, 41.65, 16.50, 2.85,
        fc="#F8FAFC", ec=C_TEAL, lw=0.55, rounding=0.28, shadow=True, left_stripe=C_TEAL, stripe_w=0.32, zorder=4, track_id="s2_hardbc_box",
        grad_lr=("#F0FCF7", "#F8FAFC"),
    )
    _add_text(
        ax, text_records, 40.85, 43.08,
        r"Hard BC: $\psi_{\partial D}|_{\partial D}\equiv 0 \Rightarrow \hat{P}_f|_{\partial D}\equiv 1$",
        fontsize=4.35, parent_box="s2_hardbc_box",
    )

    # Sheet flow arrow crossing into Caustic portrait well
    _add_arrow(ax, (49.05, 47.4), (50.50, 47.4), color=C_TEAL, lw=0.80, ms=4.6)

    # Right half: Multi-Saddle Switching Caustic Portrait inside studio plot well
    _add_plot_well(ax, 50.55, 41.65, 18.05, 16.75, zorder=2)
    xs_c = np.linspace(-1.0, 1.0, 90)
    env_b = 1.0 - xs_c ** 4
    v1_c = env_b * (0.68 - 0.36 * xs_c)
    v2_c = env_b * (0.68 + 0.36 * xs_c)
    vlse_c = -0.075 * np.log(0.5 * np.exp(-v1_c / 0.075) + 0.5 * np.exp(-v2_c / 0.075))
    px_c = 51.45 + (xs_c + 1.0) / 2.0 * 16.4
    py0_c = 46.1
    psc_c = 8.4
    cusp_y = py0_c + float(np.max(vlse_c)) * psc_c + 0.25
    ax.add_patch(mpatches.Rectangle((51.45, py0_c), 8.20, 55.6 - py0_c, fc="#F1F5F9", ec="none", alpha=0.45, zorder=2.2))
    ax.add_patch(mpatches.Rectangle((59.65, py0_c), 8.20, 55.6 - py0_c, fc="#FFF7ED", ec="none", alpha=0.45, zorder=2.2))
    ax.plot([51.15, 68.15], [py0_c, py0_c], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    _fill_vertical_gradient(ax, px_c, py0_c, py0_c + vlse_c * psc_c, C_TEAL, alpha_top=0.40, alpha_bot=0.04, zorder=3)
    ax.plot(px_c, py0_c + v1_c * psc_c, color=C_EDGE, lw=0.82, ls="--", zorder=4)
    ax.plot(px_c, py0_c + v2_c * psc_c, color=C_ORANGE, lw=0.82, ls=":", zorder=4)
    _halo_line(ax, px_c, py0_c + vlse_c * psc_c, color=C_TEAL, lw=1.40, ls="-", zorder=5)
    # Vertical caustic-switching alignment trace dropping from ridge apex to gamma=0.5 midpoint (gapped cleanly around V_Phi)
    ax.plot([59.65, 59.65], [44.2, 47.25], color=C_ORANGE, lw=0.58, ls=":", alpha=0.85, zorder=4)
    ax.plot([59.65, 59.65], [48.75, cusp_y - 0.15], color=C_ORANGE, lw=0.58, ls=":", alpha=0.85, zorder=4)
    ax.scatter([px_c[0], px_c[-1]], [py0_c, py0_c], s=11, color=C_INK, edgecolors="white", lw=0.45, zorder=7)
    ax.scatter([59.65], [cusp_y], s=30, fc="#FFEDD5", ec="none", alpha=0.80, zorder=6.5)
    ax.scatter([59.65], [cusp_y], s=13, fc="#FFFFFF", ec=C_ORANGE, lw=0.80, zorder=7)

    w1 = np.exp(-v1_c / 0.075)
    w2 = np.exp(-v2_c / 0.075)
    gam1 = (w1 / (w1 + w2))[None, :]
    cmap_gam = mcolors.LinearSegmentedColormap.from_list("gam_bar", [C_ORANGE, "#E2E8F0", C_EDGE])
    ax.imshow(gam1, extent=[51.45, 67.85, 44.15, 45.00], aspect="auto", cmap=cmap_gam, alpha=0.85, zorder=4)
    ax.add_patch(mpatches.Rectangle((51.45, 44.15), 16.4, 0.85, fc="none", ec="#94A3B8", lw=0.45, zorder=5))
    ax.scatter([59.65], [44.58], s=9.5, marker="D", fc="#FFFFFF", ec=C_ORANGE, lw=0.68, zorder=7)
    for tx_s in (51.45, 59.65, 67.85):
        ax.plot([tx_s, tx_s], [43.92, 44.15], color=C_EDGE, lw=0.48, ls="-", zorder=5)

    _add_text(ax, text_records, 59.65, 57.3, r"Caustic ridge ($V_1, V_2 \to \hat{V}_\Phi$)", fontsize=4.60, parent_box="s2_lse")
    _add_text(ax, text_records, 53.45, 53.1, r"$V_1$", fontsize=4.45, parent_box="s2_lse")
    _add_text(ax, text_records, 65.85, 53.1, r"$V_2$", fontsize=4.45, parent_box="s2_lse")
    v_phi_lbl = _add_text(ax, text_records, 59.65, 48.0, r"$\hat{V}_\Phi$", fontsize=4.35, parent_box="s2_lse")
    v_phi_lbl.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white"), pe.Normal()])
    _add_text(ax, text_records, 52.95, 42.55, r"$\partial D_L$", fontsize=4.50, parent_box="s2_lse")
    _add_text(ax, text_records, 66.35, 42.55, r"$\partial D_R$", fontsize=4.50, parent_box="s2_lse")
    _add_text(ax, text_records, 59.65, 42.55, r"$\gamma_m(x)$ switch ($\hat{V}_\Phi|_{\partial D}{\equiv}0$)", fontsize=4.40, parent_box="s2_lse")

    # Bottom Proposition 1 highlight pill with crisp emerald accent stripe
    _add_round_box(
        ax, box_records, 32.45, 35.5, 36.1, 4.9,
        fc="#F0FDF4", ec=C_TEAL, lw=0.62, rounding=0.35, shadow=True, left_stripe=C_TEAL, stripe_w=0.44, zorder=3, track_id="s2_prop1",
        grad_lr=("#E0F8EC", "#F8FEFB"),
    )
    _add_text(
        ax, text_records, 50.7, 37.95,
        r"$\hat{V}_\Phi = -\varepsilon\log\sum_{m=1}^{4}\pi_m e^{-V_m/\varepsilon}$   |   Prop. 1: $\mathcal{R}_{\mathrm{HJB}}[\hat{V}_\Phi] \equiv \sum_{m=1}^{4}\gamma_m\,\mathcal{R}_{\mathrm{HJB}}[V_m]$",
        fontsize=4.80, parent_box="s2_prop1",
    )

    # Module 2b: Doubly Unbiased 4+4 Split STDE + Real Scaling Plot (x: 31.55..69.45, y: 9.3..33.2)
    _add_sculpted_card(
        ax,
        box_records,
        text_records,
        31.55,
        9.3,
        37.9,
        23.9,
        r"2b. Doubly Unbiased $4{+}4$ Split Rademacher–$\Sigma$ STDE ($\mathcal{O}(1)$ Jet)",
        ec=C_BLUE,
        track_id="s2_stde",
        title_fs=5.20,
    )

    # Left half: Radial-shaded D_Sigma probe ellipse + principal crosshairs -> R_4(Z^A) x R_4(Z^B)
    _add_text(ax, text_records, 39.6, 28.7, r"$D_\Sigma = \Sigma\Sigma^\top$ ($\mathbf{v}^{(k)} = \Sigma\boldsymbol{\eta}^{(k)}$)", fontsize=4.50, parent_box="s2_stde")
    cx_e, cy_e = 39.6, 23.5
    ax.add_patch(
        mpatches.Ellipse(
            (cx_e, cy_e), width=9.4, height=5.35, angle=24,
            fc="#EFF6FF", ec="#BFDBFE", lw=0.40, alpha=0.55, zorder=2.6,
        )
    )
    _fill_radial_ellipse_gradient(ax, cx_e, cy_e, width=8.7, height=4.85, angle=24, zorder=3)
    ell_in = mpatches.Ellipse((cx_e, cy_e), width=5.1, height=2.85, angle=24, fc="#FFFFFF", ec="#93C5FD", lw=0.55, ls=":", zorder=3.5)
    ax.add_patch(ell_in)
    c_e, s_e = float(np.cos(np.deg2rad(24.0))), float(np.sin(np.deg2rad(24.0)))
    ax.plot([cx_e - 4.15 * c_e, cx_e + 4.15 * c_e], [cy_e - 4.15 * s_e, cy_e + 4.15 * s_e], color="#60A5FA", lw=0.45, ls=":", zorder=4)
    ax.plot([cx_e + 2.25 * s_e, cx_e - 2.25 * s_e], [cy_e - 2.25 * c_e, cy_e + 2.25 * c_e], color="#60A5FA", lw=0.45, ls=":", zorder=4)
    ax.scatter([cx_e], [cy_e], s=34, fc="#DBEAFE", ec="none", alpha=0.85, zorder=6.5)
    ax.scatter([cx_e], [cy_e], s=11, color=C_INK, edgecolors="#FFFFFF", lw=0.55, zorder=7)
    for th in np.deg2rad([20, 108, 200, 290]):
        _add_arrow(ax, (cx_e, cy_e), (cx_e + 3.75 * np.cos(th), cy_e + 2.12 * np.sin(th)), color=C_BLUE, lw=0.78, ms=4.4, zorder=5)
    for th in np.deg2rad([62, 152, 244, 336]):
        _add_arrow(ax, (cx_e, cy_e), (cx_e + 3.45 * np.cos(th), cy_e + 1.98 * np.sin(th)), color=C_ORANGE, lw=0.78, ls="--", ms=4.4, zorder=5)

    # Paired split estimator pills directly under probe ellipse
    _add_arrow(ax, (35.8, 20.3), (35.8, 18.05), color=C_BLUE, lw=0.72, ms=4.2)
    _add_arrow(ax, (43.4, 20.3), (43.4, 18.05), color=C_ORANGE, lw=0.72, ls="--", ms=4.2)
    _add_round_box(
        ax, box_records, 32.45, 15.45, 6.3, 2.35,
        fc="#EFF6FF", ec=C_BLUE, lw=0.58, rounding=0.28, shadow=True, left_stripe=C_BLUE, stripe_w=0.26, zorder=4, track_id="s2_za",
        grad_lr=("#E4F0FF", "#F6FAFF"),
    )
    _add_text(ax, text_records, 35.70, 16.62, r"$\mathcal{R}_4(Z^{(A)})$", fontsize=4.45, parent_box="s2_za")
    _draw_operator_node(ax, 39.6, 16.62, radius=0.54, ec=C_SLATE, kind="times", zorder=7)
    _add_arrow(ax, (39.6, 16.00), (39.6, 14.22), color=C_SLATE, lw=0.72, ms=4.0, zorder=6)
    ax.scatter([39.6], [14.10], s=9, fc="#FFFFFF", ec=C_BLUE, lw=0.55, zorder=7)
    _add_round_box(
        ax, box_records, 40.45, 15.45, 6.3, 2.35,
        fc="#FFF7ED", ec=C_ORANGE, lw=0.58, rounding=0.28, shadow=True, left_stripe=C_ORANGE, stripe_w=0.26, zorder=4, track_id="s2_zb",
        grad_lr=("#FFEDD5", "#FFF9F2"),
    )
    _add_text(ax, text_records, 43.70, 16.62, r"$\mathcal{R}_4(Z^{(B)})$", fontsize=4.45, parent_box="s2_zb")
    ax.plot([47.62, 47.62], [15.35, 29.50], color=C_HAIR, lw=0.52, ls="-", zorder=3)

    # Right half: Real log-log scaling plot inside studio plot well
    _add_plot_well(ax, 48.30, 15.15, 20.30, 14.55, zorder=2)
    _add_text(ax, text_records, 59.1, 28.7, r"Empirical Cost ($d=2 \to 50$)", fontsize=4.60, parent_box="s2_stde")
    dims = np.array([float(r["d"]) for r in stde_data])
    ag_ms = np.array([float(r["autograd_exact_ms"]) for r in stde_data])
    st_ms = np.array([float(r["stde_k8_ms"]) for r in stde_data])
    gx0, gx1 = 51.4, 67.3
    gy0, gy1 = 17.7, 26.2
    x_map = gx0 + (np.log10(dims) - np.log10(dims[0])) / (np.log10(dims[-1]) - np.log10(dims[0])) * (gx1 - gx0)
    y_lo, y_hi = np.log10(42.0), np.log10(2300.0)
    y_ag = gy0 + (np.log10(ag_ms) - y_lo) / (y_hi - y_lo) * (gy1 - gy0)
    y_st = gy0 + (np.log10(st_ms) - y_lo) / (y_hi - y_lo) * (gy1 - gy0)

    for ref_ms, ref_lbl in ((100.0, "100"), (1000.0, "1k")):
        y_ref_g = gy0 + (np.log10(ref_ms) - y_lo) / (y_hi - y_lo) * (gy1 - gy0)
        ax.plot([gx0, gx1], [y_ref_g, y_ref_g], color=C_HAIR, lw=0.45, ls=":", zorder=2.5)
        ax.plot([gx0 - 0.25, gx0], [y_ref_g, y_ref_g], color=C_EDGE, lw=0.48, ls="-", zorder=3)
        _add_text(ax, text_records, gx0 - 0.55, y_ref_g, ref_lbl, fontsize=3.95, ha="right", parent_box="s2_stde")

    ax.plot([gx0, gx1], [gy0, gy0], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    ax.plot([gx0, gx0], [gy0, gy1], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    for d_tk in (2.0, 8.0, 20.0, 50.0):
        xt_k = gx0 + (np.log10(d_tk) - np.log10(dims[0])) / (np.log10(dims[-1]) - np.log10(dims[0])) * (gx1 - gx0)
        ax.plot([xt_k, xt_k], [gy0, gy0 - 0.28], color=C_EDGE, lw=0.48, ls="-", zorder=3)
        if d_tk > 2.0:
            ax.plot([xt_k, xt_k], [gy0, gy1], color=C_HAIR, lw=0.40, ls=":", zorder=2.4)

    x_dense = np.linspace(float(x_map[0]), float(x_map[-1]), 120)
    y_st_d = np.interp(x_dense, x_map, y_st)
    y_ag_d = np.interp(x_dense, x_map, y_ag)
    m_wedge = y_ag_d >= y_st_d
    _fill_between_curves_gradient(ax, x_dense[m_wedge], y_st_d[m_wedge], y_ag_d[m_wedge], C_ORANGE, alpha_top=0.34, alpha_bot=0.05, zorder=3)
    ax.plot(x_map, y_ag, color=C_ORANGE, lw=1.05, ls="--", zorder=4)
    ax.scatter(x_map, y_ag, s=9, fc="#FFFFFF", ec=C_ORANGE, lw=0.65, zorder=5)
    _halo_line(ax, x_map, y_st, color=C_BLUE, lw=1.25, ls="-", zorder=5)
    ax.scatter(x_map, y_st, s=9, color=C_BLUE, edgecolors="white", lw=0.35, zorder=6)

    ax.plot([x_map[-1] - 0.28, x_map[-1] + 0.28], [y_ag[-1], y_ag[-1]], color=C_INK, lw=0.50, ls="-", zorder=6.5)
    ax.plot([x_map[-1] - 0.28, x_map[-1] + 0.28], [y_st[-1], y_st[-1]], color=C_INK, lw=0.50, ls="-", zorder=6.5)
    ax.annotate(
        "", xy=(x_map[-1], y_ag[-1] - 0.15), xytext=(x_map[-1], y_st[-1] + 0.15),
        arrowprops={"arrowstyle": "<->", "color": C_INK, "lw": 0.65, "shrinkA": 0, "shrinkB": 0},
        zorder=7,
    )
    _add_text(ax, text_records, 56.6, 25.3, rf"Autograd ({ag_ms[-1]:,.0f} ms)", fontsize=4.25, parent_box="s2_stde")
    _add_text(ax, text_records, 60.0, 18.6, rf"STDE ({st_ms[-1]:.0f} ms)", fontsize=4.25, parent_box="s2_stde")
    _add_round_box(
        ax, box_records, 61.85, 21.50, 4.05, 2.00,
        fc="#FFFFFF", ec=C_ORANGE, lw=0.52, rounding=0.25, shadow=True, zorder=6, track_id="s2_speedup_pill",
        grad_lr=("#FFEDD5", "#FFF7ED"), inset_border=True,
    )
    _add_text(ax, text_records, 63.88, 22.50, rf"${ag_ms[-1]/st_ms[-1]:.1f}{{\times}}$", fontsize=4.30, parent_box="s2_speedup_pill")
    _add_text(ax, text_records, gx0 + 0.6, 16.1, r"$d{=}2$", fontsize=4.15, parent_box="s2_stde")
    _add_text(ax, text_records, float(x_map[2]), 16.1, r"$8$", fontsize=4.15, parent_box="s2_stde")
    _add_text(ax, text_records, float(x_map[4]), 16.1, r"$20$", fontsize=4.15, parent_box="s2_stde")
    _add_text(ax, text_records, gx1 - 0.9, 16.1, r"$d{=}50$", fontsize=4.15, parent_box="s2_stde")

    # Bottom unbiasedness pill
    _add_round_box(
        ax, box_records, 32.45, 10.0, 36.1, 4.1,
        fc="#F8FAFC", ec=C_HAIR, lw=0.58, rounding=0.32, shadow=True, left_stripe=C_BLUE, stripe_w=0.40, zorder=3, track_id="s2_unb",
        grad_lr=("#E8F2FF", "#F8FBFF"),
    )
    _add_text(
        ax, text_records, 50.7, 12.05,
        r"$\mathcal{L}_{\mathrm{PDE}} = \mathbb{E}[w_{\mathrm{det}}^2\,\mathcal{R}_4(Z^{(A)})\,\mathcal{R}_4(Z^{(B)})]$,   $\mathbb{E}_Z[\widehat{\mathcal{D}}_8] = \operatorname{tr}(D_\Sigma\nabla_x^2\hat{V}_\Phi)$ ($\gamma_m \perp Z$)",
        fontsize=4.60, parent_box="s2_unb",
    )


def _draw_stage3_corridor_inference(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
    m2_data: Any,
    m4_data: Any,
    m1_data: Any,
    lat_lo: float,
    lat_hi: float,
) -> None:
    """Stage III (x: 74.15..99.15, y: 8.4..66.0): B2 spiral disc + B4 KDE branching, B1 FPFT, and B1 IS vs SuS."""
    _add_stage_column(
        ax,
        box_records,
        text_records,
        74.15,
        8.4,
        25.00,
        57.6,
        numeral="III",
        title="Corridor & Dual Inference",
        accent=C_ORANGE,
        track_id="s3_outer",
    )

    # Module 3a: Phase-2 Doob-Girsanov Tube (x: 74.95..98.35, y: 42.9..61.6)
    _add_sculpted_card(
        ax,
        box_records,
        text_records,
        74.95,
        42.9,
        23.40,
        18.7,
        "3a. Phase-2 Doob–Girsanov Tube",
        ec=C_ORANGE,
        track_id="s3_tube",
        title_fs=5.10,
    )

    # Left visual: Real B2 Hypoelliptic Polar Disc inside matching studio plot well
    _add_plot_well(ax, 75.60, 49.35, 9.85, 8.55, zorder=1.6)
    cx_p, cy_p, rad_p = 80.52, 53.62, 3.78
    ax.add_patch(mpatches.Circle((cx_p, cy_p), radius=rad_p + 0.44, fc="none", ec="#94A3B8", lw=0.35, ls=":", alpha=0.65, zorder=1.65))
    ax.add_patch(mpatches.Circle((cx_p, cy_p), radius=rad_p + 0.34, fc="none", ec="#FED7AA", lw=0.68, alpha=0.78, zorder=1.7))
    ax.add_patch(mpatches.Circle((cx_p, cy_p), radius=rad_p + 0.22, fc="#FFFFFF", ec="#CBD5E1", lw=0.45, zorder=1.8))
    disc_clip = mpatches.Circle((cx_p, cy_p), radius=rad_p, fc="#FFFFFF", ec="none", zorder=2)
    ax.add_patch(disc_clip)
    x1g2 = m2_data["phase_x1_grid"]
    x2g2 = m2_data["phase_x2_grid"]
    vg2 = m2_data["phase_v_pred"]
    rmax2 = float(np.max(np.hypot(x1g2, x2g2)))
    cmap_pot = fu.make_potential_cmap()
    xp_m = cx_p + (x1g2 / rmax2) * rad_p
    yp_m = cy_p + (x2g2 / rmax2) * rad_p
    vz_m = np.clip(vg2, 0.0, float(np.nanpercentile(vg2, 97)))
    cf2 = ax.contourf(xp_m, yp_m, vz_m, levels=10, cmap=cmap_pot, alpha=0.82, zorder=3)
    cf2.set_clip_path(disc_clip)
    ax.plot([cx_p - rad_p, cx_p + rad_p], [cy_p, cy_p], color=C_INK, lw=0.35, ls=":", alpha=0.28, zorder=3.5)
    ax.plot([cx_p, cx_p], [cy_p - rad_p, cy_p + rad_p], color=C_INK, lw=0.35, ls=":", alpha=0.28, zorder=3.5)
    cs2 = ax.contour(xp_m, yp_m, vz_m, levels=5, colors=C_INK, linewidths=0.28, alpha=0.25, zorder=4)
    cs2.set_clip_path(disc_clip)
    traj2 = m2_data["phase_traj_hist"]
    b2_exit_x, b2_exit_y = [], []
    for tr_i in [0, 3, 6]:
        tx2 = cx_p + (traj2[:, tr_i, 0] / rmax2) * rad_p
        ty2 = cy_p + (traj2[:, tr_i, 1] / rmax2) * rad_p
        ln2, = ax.plot(tx2, ty2, color=C_ORANGE, lw=0.72, ls="-", zorder=5)
        ln2.set_path_effects([pe.Stroke(linewidth=1.55, foreground="white"), pe.Normal()])
        ln2.set_clip_path(disc_clip)
        if tr_i in (0, 3) and len(tx2) > 4:
            k_a = int(0.68 * (len(tx2) - 1))
            _add_arrow(
                ax,
                (float(tx2[k_a]), float(ty2[k_a])),
                (float(tx2[min(k_a + 2, len(tx2) - 1)]), float(ty2[min(k_a + 2, len(ty2) - 1)])),
                color=C_ORANGE, lw=0.72, ms=3.5, zorder=6,
            )
        b2_exit_x.append(float(tx2[-1]))
        b2_exit_y.append(float(ty2[-1]))
    th_ring = np.linspace(0.0, 2.0 * np.pi, 100)
    ax.plot(cx_p + rad_p * np.cos(th_ring), cy_p + rad_p * np.sin(th_ring), color=C_INK, lw=0.75, ls="--", zorder=6)
    for deg_tick in range(0, 360, 45):
        th_tk = np.deg2rad(float(deg_tick))
        ct_k, st_k = float(np.cos(th_tk)), float(np.sin(th_tk))
        is_card = (deg_tick % 90 == 0)
        r_out = rad_p + (0.26 if is_card else 0.18)
        ax.plot(
            [cx_p + (rad_p + 0.02) * ct_k, cx_p + r_out * ct_k],
            [cy_p + (rad_p + 0.02) * st_k, cy_p + r_out * st_k],
            color=C_SLATE if is_card else "#94A3B8",
            lw=0.52 if is_card else 0.38,
            ls="-",
            zorder=5.8,
        )
    ax.scatter(b2_exit_x, b2_exit_y, s=8, fc=C_ORANGE, ec="white", lw=0.45, zorder=7)
    ax.scatter([cx_p], [cy_p], s=18, fc="#FFFFFF", ec=C_BLUE, lw=0.55, zorder=6.8)
    ax.scatter([cx_p], [cy_p], s=8, color=C_INK, edgecolors="white", lw=0.40, zorder=7)
    _add_text(ax, text_records, cx_p, 48.35, "B2 spiral tube", fontsize=4.25, parent_box="s3_tube")

    ax.plot([86.12, 86.12], [48.1, 58.1], color=C_HAIR, lw=0.55, ls="-", zorder=3)

    # Right visual: Real B4 8D Multi-Saddle Corridor Tree inside studio plot well
    _add_plot_well(ax, 86.80, 49.35, 10.90, 8.55, zorder=1.6)
    s_h = m4_data["sym_s_hist"]
    rp_h = m4_data["sym_rp_hist"]
    b_th = float(m4_data["sym_b_th"][0])
    sx0, sx1 = 87.10, 97.40
    sy0, sy1 = 49.65, 57.6
    rp_hi = max(float(np.max(rp_h)), 0.72)

    def map_s(v: np.ndarray | float) -> np.ndarray | float:
        return sx0 + (np.asarray(v) + 1.25) / 2.50 * (sx1 - sx0)

    def map_rp(v: np.ndarray | float) -> np.ndarray | float:
        return sy0 + np.clip(np.asarray(v) / rp_hi, 0.0, 1.0) * (sy1 - sy0)

    pts_kde = np.column_stack([np.clip(s_h.ravel(), -1.2, 1.2), np.clip(rp_h.ravel(), 0.0, rp_hi)])
    sg_k, rg_k = np.meshgrid(np.linspace(-1.22, 1.22, 42), np.linspace(0.0, rp_hi, 34))
    z_kde = fu.kde_2d(pts_kde[::4], sg_k, rg_k, min_hx=0.14, min_hy=0.06)
    k_lvls = np.linspace(0.18 * float(np.max(z_kde)), float(np.max(z_kde)), 5)
    kde_clip = mpatches.Rectangle((sx0, sy0), sx1 - sx0, sy1 - sy0, fc="none", ec="none", zorder=1)
    ax.add_patch(kde_clip)
    cf_kde = ax.contourf(
        map_s(sg_k), map_rp(rg_k), z_kde,
        levels=k_lvls, colors=["#EFF6FF", "#DCE7F5", "#BFDBFE", "#93C5FD"], alpha=0.52, zorder=2.2,
    )
    cf_kde.set_clip_path(kde_clip)

    ax.plot([sx0, sx1], [sy0, sy0], color=C_EDGE, lw=0.52, ls="-", zorder=3)
    for tx_b in np.linspace(sx0, sx1, 4):
        ax.plot([tx_b, tx_b], [sy0, sy0 - 0.24], color=C_EDGE, lw=0.45, ls="-", zorder=3)
    xw_l, xw_r = float(map_s(-b_th)), float(map_s(b_th))
    ax.add_patch(mpatches.Rectangle((sx0, sy0), max(0.0, xw_l - sx0), sy1 - sy0, fc="#FFF7ED", ec="none", alpha=0.55, zorder=1.9))
    ax.add_patch(mpatches.Rectangle((xw_r, sy0), max(0.0, sx1 - xw_r), sy1 - sy0, fc="#EFF6FF", ec="none", alpha=0.55, zorder=1.9))
    ax.add_patch(mpatches.Rectangle((sx0, sy1 - 0.18), max(0.0, xw_l - sx0), 0.18, fc=C_ORANGE, ec="none", alpha=0.55, zorder=2.5))
    ax.add_patch(mpatches.Rectangle((xw_r, sy1 - 0.18), max(0.0, sx1 - xw_r), 0.18, fc=C_BLUE, ec="none", alpha=0.55, zorder=2.5))
    ax.plot([float(map_s(0.0)), float(map_s(0.0))], [sy0, sy1], color="#94A3B8", lw=0.40, ls=":", zorder=3.2)
    ax.plot([xw_l, xw_l], [sy0, sy1], color=C_INK, lw=0.65, ls="--", zorder=4)
    ax.plot([xw_r, xw_r], [sy0, sy1], color=C_INK, lw=0.65, ls="--", zorder=4)
    arr_neg, arr_pos = False, False
    for tr_j in range(min(12, s_h.shape[1])):
        col_b = C_BLUE if s_h[-1, tr_j] >= 0.0 else C_ORANGE
        xs_tr = np.clip(map_s(s_h[:, tr_j]), sx0, sx1)
        ys_tr = map_rp(rp_h[:, tr_j])
        _halo_line(ax, xs_tr, ys_tr, color=col_b, lw=0.62, ls="-", zorder=5, halo_extra=0.65)
        if col_b == C_ORANGE and not arr_neg and len(xs_tr) > 4:
            k_b = int(0.70 * (len(xs_tr) - 1))
            _add_arrow(
                ax,
                (float(xs_tr[k_b]), float(ys_tr[k_b])),
                (float(xs_tr[min(k_b + 2, len(xs_tr) - 1)]), float(ys_tr[min(k_b + 2, len(ys_tr) - 1)])),
                color=C_ORANGE, lw=0.65, ms=3.4, zorder=6,
            )
            arr_neg = True
        elif col_b == C_BLUE and not arr_pos and len(xs_tr) > 4:
            k_b = int(0.70 * (len(xs_tr) - 1))
            _add_arrow(
                ax,
                (float(xs_tr[k_b]), float(ys_tr[k_b])),
                (float(xs_tr[min(k_b + 2, len(xs_tr) - 1)]), float(ys_tr[min(k_b + 2, len(ys_tr) - 1)])),
                color=C_BLUE, lw=0.65, ms=3.4, zorder=6,
            )
            arr_pos = True
        ax.scatter([float(xs_tr[-1])], [float(ys_tr[-1])], s=7, fc=col_b, ec="white", lw=0.40, zorder=6)
    ax.scatter([float(map_s(0.0))], [sy0], s=16, fc="#FFFFFF", ec=C_SLATE, lw=0.52, zorder=6.8)
    ax.scatter([float(map_s(0.0))], [sy0], s=8, color=C_INK, edgecolors="white", lw=0.40, zorder=7)
    _add_text(ax, text_records, (sx0 + sx1) * 0.5, 48.35, r"B4 8D ($\pm b_{\mathrm{th}}$)", fontsize=4.25, parent_box="s3_tube")

    # Warm curriculum strip inside 3a bottom
    _add_round_box(
        ax, box_records, 75.60, 43.45, 22.1, 3.85,
        fc="#FFF7ED", ec="#FDBA74", lw=0.58, rounding=0.30, shadow=True, left_stripe=C_ORANGE, stripe_w=0.35, zorder=3, track_id="s3_tstrip",
        grad_lr=("#FFEAD2", "#FFFBF5"),
    )
    _add_text(
        ax, text_records, 86.80, 46.10,
        r"$\tilde{f} = f - D_\Sigma\nabla_x\hat{V}_\Phi$ ($\hat{V}_\Phi/\varepsilon \leq 22$)",
        fontsize=4.50, parent_box="s3_tstrip",
    )
    _add_text(
        ax, text_records, 86.80, 44.40,
        r"60–70% tube + global mix, EMA 0.992",
        fontsize=4.35, parent_box="s3_tstrip",
    )

    # Module 3b: Mode A Single-Pass Surrogate (x: 74.95..98.35, y: 26.1..41.3)
    _add_sculpted_card(
        ax,
        box_records,
        text_records,
        74.95,
        26.1,
        23.40,
        15.2,
        "3b. Mode A: Single-Pass Surrogate",
        ec=C_BLUE,
        track_id="s3_modea",
        title_fs=5.10,
    )
    well_modea = _add_plot_well(ax, 75.55, 27.05, 11.05, 10.40, zorder=2)
    top_bar_modea = mpatches.Rectangle((75.55, 27.05 + 10.40 - 0.20), 11.05, 0.20, facecolor=C_BLUE, edgecolor="none", alpha=0.85, zorder=2.6)
    top_bar_modea.set_clip_path(well_modea)
    ax.add_patch(top_bar_modea)
    ft = m1_data["fpft_t"]
    fp_true = m1_data["fpft_pdf_true"]
    fp_pred = m1_data["fpft_pdf_ld_full"]
    fp_pnet = m1_data["fpft_pdf_piratenet_hjb_hardbc"]
    fmax = max(float(np.max(fp_true)), float(np.max(fp_pred)), 1e-9) * 1.44
    xt = 76.15 + (ft - float(ft.min())) / max(float(ft.max() - ft.min()), 1e-9) * 9.90
    yb_f = 29.6
    for y_ref_f in (yb_f + 2.9, yb_f + 5.8):
        ax.plot([76.05, 86.25], [y_ref_f, y_ref_f], color=C_HAIR, lw=0.38, ls=":", zorder=2.4)
    ax.plot([76.05, 86.25], [yb_f, yb_f], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    ax.plot([76.05, 76.05], [yb_f, yb_f + 6.2], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    for y_tk_f in (yb_f + 2.9, yb_f + 5.8):
        ax.plot([75.82, 76.05], [y_tk_f, y_tk_f], color=C_EDGE, lw=0.45, ls="-", zorder=3)
    for tx_f in np.linspace(76.15, 86.05, 4):
        ax.plot([tx_f, tx_f], [yb_f, yb_f - 0.24], color=C_EDGE, lw=0.45, ls="-", zorder=3)
    pnet_ratio = fp_pnet / fmax
    ratio_cap = 1.02
    x_seg: list[float] = []
    r_seg: list[float] = []
    for k_pt in range(len(xt) - 1):
        xk0, xk1 = float(xt[k_pt]), float(xt[k_pt + 1])
        rk0, rk1 = float(pnet_ratio[k_pt]), float(pnet_ratio[k_pt + 1])
        in0, in1 = (0.0 <= rk0 <= ratio_cap), (0.0 <= rk1 <= ratio_cap)
        if in0:
            x_seg.append(xk0)
            r_seg.append(rk0)
        if in0 != in1 and abs(rk1 - rk0) > 1e-12:
            t_cr = (ratio_cap - rk0) / (rk1 - rk0)
            if 0.0 <= t_cr <= 1.0:
                x_seg.append(xk0 + t_cr * (xk1 - xk0))
                r_seg.append(ratio_cap)
            if in0 and not in1:
                x_seg.append(np.nan)
                r_seg.append(np.nan)
    if 0.0 <= float(pnet_ratio[-1]) <= ratio_cap:
        x_seg.append(float(xt[-1]))
        r_seg.append(float(pnet_ratio[-1]))
    ax.plot(np.asarray(x_seg), yb_f + 5.8 * np.asarray(r_seg), color="#0F8C9D", lw=0.72, ls="--", zorder=4)
    _fill_vertical_gradient(ax, xt, yb_f, yb_f + 5.8 * (fp_pred / fmax), C_BLUE, alpha_top=0.38, alpha_bot=0.03, zorder=3)
    _halo_line(ax, xt, yb_f + 5.8 * (fp_pred / fmax), color=C_BLUE, lw=1.20, ls="-", zorder=5)
    ax.plot(xt, yb_f + 5.8 * (fp_true / fmax), color=C_INK, lw=0.95, ls=":", zorder=6)

    # Compact 3-item horizontal inline legend strictly above curve peak
    ax.plot([76.05, 76.95], [36.25, 36.25], color=C_BLUE, lw=1.15, ls="-", zorder=7)
    _add_text(ax, text_records, 77.12, 36.25, "Ours", fontsize=3.95, ha="left", parent_box="s3_modea")
    ax.plot([79.55, 80.50], [36.25, 36.25], color=C_INK, lw=1.00, ls=(0, (1.2, 1.1)), zorder=7)
    _add_text(ax, text_records, 80.68, 36.25, "PDE", fontsize=3.95, ha="left", parent_box="s3_modea")
    ax.plot([82.85, 83.95], [36.25, 36.25], color="#0F8C9D", lw=0.88, ls=(0, (2.2, 1.2)), zorder=7)
    _add_text(ax, text_records, 84.12, 36.25, "Base", fontsize=3.95, ha="left", parent_box="s3_modea")
    _add_text(ax, text_records, 81.1, 27.8, r"$\hat{f}_{\tau_D}(t) = \partial_t\hat{P}_f$", fontsize=4.60, parent_box="s3_modea")

    ax.plot([87.12, 87.12], [27.15, 37.35], color=C_HAIR, lw=0.52, ls="-", zorder=3)
    _add_arrow(ax, (92.68, 34.40), (92.68, 33.36), color=C_BLUE, lw=0.62, ms=3.3, zorder=4)
    _add_arrow(ax, (92.68, 30.75), (92.68, 29.70), color=C_BLUE, lw=0.62, ms=3.3, zorder=4)
    _add_round_box(
        ax, box_records, 87.65, 34.45, 10.05, 2.80,
        fc="#F8FAFC", ec=C_HAIR, lw=0.50, rounding=0.26, shadow=True, zorder=3, track_id="s3_modea_eq",
        grad_lr=("#F3F6FA", "#FFFFFF"),
    )
    _add_text(ax, text_records, 92.68, 35.85, r"$\hat{P}_f = e^{-\hat{V}_\Phi/\varepsilon}$", fontsize=4.65, parent_box="s3_modea_eq")
    _add_round_box(
        ax, box_records, 87.65, 30.80, 10.05, 2.50,
        fc="#EFF6FF", ec=C_BLUE, lw=0.65, rounding=0.28, shadow=True, left_stripe=C_BLUE, stripe_w=0.32, zorder=4, track_id="s3_lat_pill",
        grad_lr=("#DCEBFF", "#F4F9FF"), inset_border=True,
    )
    _add_text(ax, text_records, 92.78, 32.05, f"{lat_lo:.2f}–{lat_hi:.2f} ms/q", fontsize=4.35, parent_box="s3_lat_pill")
    _add_round_box(
        ax, box_records, 87.65, 27.20, 10.05, 2.45,
        fc="#F8FAFC", ec=C_HAIR, lw=0.50, rounding=0.26, shadow=True, zorder=3, track_id="s3_zero_pill",
        grad_lr=("#F3F6FA", "#FFFFFF"),
    )
    _add_text(ax, text_records, 92.68, 28.42, "Zero rollouts", fontsize=4.35, parent_box="s3_zero_pill")

    # Module 3c: Mode B Certified IS (x: 74.95..98.35, y: 9.3..24.5)
    _add_sculpted_card(
        ax,
        box_records,
        text_records,
        74.95,
        9.3,
        23.40,
        15.2,
        "3c. Mode B: Gobet-Shifted Certified IS",
        ec=C_TEAL,
        track_id="s3_modeb",
        title_fs=5.05,
    )
    well_modeb = _add_plot_well(ax, 75.55, 10.25, 11.05, 10.40, zorder=2)
    top_bar_modeb = mpatches.Rectangle((75.55, 10.25 + 10.40 - 0.20), 11.05, 0.20, facecolor=C_TEAL, edgecolor="none", alpha=0.85, zorder=2.6)
    top_bar_modeb.set_clip_path(well_modeb)
    ax.add_patch(top_bar_modeb)
    c_mean = m1_data["conv_running_mean"][19:500]
    c_se = m1_data["conv_running_se"][19:500]
    p_ref = float(m1_data["conv_pf_pde"].item())
    p_sus = float(m1_data["conv_pf_sus"].item())
    se_sus = float(m1_data["conv_se_sus"].item())
    ns_log = np.log10(np.arange(20, 501, dtype=float))
    xn = 76.15 + (ns_log - ns_log[0]) / (ns_log[-1] - ns_log[0]) * 9.80
    cy0, ch = 12.9, 5.7
    clo, chi = 2.85e-6, 5.35e-6
    y_sus_lo = cy0 + np.clip((p_sus - se_sus - clo) / (chi - clo), 0.0, 1.0) * ch
    y_sus_hi = cy0 + np.clip((p_sus + se_sus - clo) / (chi - clo), 0.0, 1.0) * ch
    y_m = cy0 + np.clip((c_mean - clo) / (chi - clo), 0.0, 1.0) * ch
    y_lo_c = cy0 + np.clip((c_mean - c_se - clo) / (chi - clo), 0.0, 1.0) * ch
    y_hi_c = cy0 + np.clip((c_mean + c_se - clo) / (chi - clo), 0.0, 1.0) * ch
    y_ref = cy0 + ((p_ref - clo) / (chi - clo)) * ch

    ax.fill_between([76.15, 85.95], y_sus_lo, y_sus_hi, color=fu.SUS_BAND_FILL, alpha=0.80, zorder=2.5)
    ax.plot([76.15, 85.95], [y_sus_lo, y_sus_lo], color=fu.SUS_BAND_EDGE, lw=0.55, ls="--", zorder=3)
    ax.plot([76.15, 85.95], [y_sus_hi, y_sus_hi], color=fu.SUS_BAND_EDGE, lw=0.55, ls="--", zorder=3)
    ax.plot([76.05, 86.05], [cy0, cy0], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    ax.plot([76.05, 76.05], [cy0, cy0 + 6.0], color=C_EDGE, lw=0.55, ls="-", zorder=3)
    for y_tk_c in (cy0 + 1.9, cy0 + 4.4):
        ax.plot([75.82, 76.05], [y_tk_c, y_tk_c], color=C_EDGE, lw=0.45, ls="-", zorder=3)
    for tx_c in np.linspace(76.15, 85.95, 4):
        ax.plot([tx_c, tx_c], [cy0, cy0 - 0.24], color=C_EDGE, lw=0.45, ls="-", zorder=3)
    ax.fill_between(xn, y_lo_c, y_hi_c, color="#A7F3D0", alpha=0.85, zorder=4)
    _halo_line(ax, xn, y_m, color=C_TEAL, lw=1.10, ls="-", zorder=5, halo_extra=0.85)
    ax.plot([76.15, 85.95], [y_ref, y_ref], color=C_INK, lw=0.75, ls=":", zorder=6)

    # Compact inline key (IS, PDE) top-left + SuS (30k) inside upper band
    ax.plot([76.25, 77.10], [19.45, 19.45], color=C_TEAL, lw=1.10, ls="-", zorder=7)
    _add_text(ax, text_records, 77.28, 19.45, "IS", fontsize=3.95, ha="left", parent_box="s3_modeb")
    ax.plot([79.20, 80.10], [19.45, 19.45], color=C_INK, lw=0.85, ls=":", zorder=7)
    _add_text(ax, text_records, 80.28, 19.45, "PDE", fontsize=3.95, ha="left", parent_box="s3_modeb")
    _add_text(ax, text_records, 82.5, 17.95, r"SuS ($30\mathrm{k}$)", fontsize=3.95, parent_box="s3_modeb")
    _add_text(ax, text_records, 81.1, 11.05, r"$N_{\mathrm{IS}}{=}500$ ($\pm 1\,\mathrm{SE}$)", fontsize=4.40, parent_box="s3_modeb")

    ax.plot([87.12, 87.12], [10.35, 20.55], color=C_HAIR, lw=0.52, ls="-", zorder=3)
    _add_arrow(ax, (92.68, 17.75), (92.68, 16.80), color=C_TEAL, lw=0.62, ms=3.3, zorder=4)
    _add_arrow(ax, (92.68, 14.25), (92.68, 13.25), color=C_TEAL, lw=0.62, ms=3.3, zorder=4)
    _add_round_box(
        ax, box_records, 87.65, 17.80, 10.05, 2.65,
        fc="#F8FAFC", ec=C_HAIR, lw=0.50, rounding=0.26, shadow=True, zorder=3, track_id="s3_modeb_deff",
        grad_lr=("#F3F6FA", "#FFFFFF"),
    )
    _add_text(ax, text_records, 92.68, 19.12, r"$d_{\mathrm{eff}}{=}0.5826\sigma_n\sqrt{\varepsilon\Delta t}$", fontsize=3.95, parent_box="s3_modeb_deff")
    _add_round_box(
        ax, box_records, 87.65, 14.30, 10.05, 2.45,
        fc="#F8FAFC", ec=C_HAIR, lw=0.50, rounding=0.26, shadow=True, zorder=3, track_id="s3_modeb_est",
        grad_lr=("#F3F6FA", "#FFFFFF"),
    )
    _add_text(ax, text_records, 92.68, 15.52, r"$\hat{P}_f^{\mathrm{IS}} \pm \mathrm{SE}$ via $\hat{Y}_i$", fontsize=4.30, parent_box="s3_modeb_est")
    _add_round_box(
        ax, box_records, 87.65, 10.45, 10.05, 2.75,
        fc="#ECFDF5", ec=C_TEAL, lw=0.65, rounding=0.28, shadow=True, left_stripe=C_TEAL, stripe_w=0.32, zorder=4, track_id="s3_vrf_pill",
        grad_lr=("#D1FAE5", "#F0FDF7"), inset_border=True,
    )
    _add_text(ax, text_records, 92.78, 11.82, r"VRF $10^4$–$10^7\times$ (56–98%)", fontsize=3.95, parent_box="s3_vrf_pill")


def _draw_flows_and_rail(
    ax: plt.Axes,
    box_records: list[dict[str, Any]],
    text_records: list[dict[str, Any]],
) -> None:
    """Draw zero-crossing inter-stage Bezier conduits with shadowed tensor badges and symmetrical bottom rail."""
    # Gutter I -> II (x_bus = 28.78): ZERO crossing
    _draw_port(ax, 26.00, 47.70, C_TEAL, zorder=8)
    _add_arrow(ax, (26.30, 47.70), (31.40, 47.70), color=C_TEAL, lw=1.08, ms=6.2)
    _add_round_box(
        ax, box_records, 27.18, 48.55, 3.20, 2.05,
        fc="#FFFFFF", ec=C_TEAL, lw=0.50, rounding=0.28, shadow=True, zorder=8, track_id="bus_b_ell",
        grad_tb=("#FFFFFF", "#E6FCF2"),
    )
    _add_text(ax, text_records, 28.78, 49.58, r"$\mathbf{b},\boldsymbol{\ell}$", fontsize=4.00, parent_box="bus_b_ell", zorder=9)
    _draw_port(ax, 31.55, 47.70, C_TEAL, zorder=8)

    # Bottom trunk output (1b) enters x_bus=28.78 at y=21.2 -> right to 2b & rounded Bezier conduit up to 2a (y=43.2)
    x_b12 = 28.78
    _draw_port(ax, 26.00, 21.2, C_BLUE, zorder=8)
    _halo_line(ax, np.array([26.30, x_b12]), np.array([21.2, 21.2]), color=C_BLUE, lw=1.08, ls="-", zorder=5, halo_extra=1.32)
    _halo_rounded_conduit(ax, [(x_b12, 21.2), (x_b12, 43.2), (30.55, 43.2)], color=C_TEAL, lw=1.08, ls="-", radius=0.75, zorder=5, halo_extra=1.32)
    ax.scatter([x_b12], [21.2], s=22, fc="#FFFFFF", ec=C_TEAL, lw=0.75, zorder=8)
    ax.scatter([x_b12], [21.2], s=6, fc=C_TEAL, ec="none", zorder=8.2)
    _add_round_box(
        ax, box_records, 27.48, 31.0, 2.60, 2.05,
        fc="#FFFFFF", ec=C_BLUE, lw=0.50, rounding=0.28, shadow=True, zorder=8, track_id="bus_tau",
        grad_tb=("#FFFFFF", "#E8F2FF"),
    )
    _add_text(ax, text_records, 28.78, 32.02, r"$\boldsymbol{\tau}$", fontsize=4.30, parent_box="bus_tau", zorder=9)
    _add_arrow(ax, (x_b12, 21.2), (31.40, 21.2), color=C_BLUE, lw=1.08, ms=6.2)
    _add_arrow(ax, (30.35, 43.2), (31.40, 43.2), color=C_TEAL, lw=1.08, ms=6.2)
    _draw_port(ax, 31.55, 21.2, C_BLUE, zorder=8)
    _draw_port(ax, 31.55, 43.2, C_TEAL, zorder=8)

    # Gutter II -> III (x_bus = 72.20)
    x_b23 = 72.20
    _draw_port(ax, 69.45, 37.95, C_SLATE, zorder=8)
    _halo_line(ax, np.array([69.75, x_b23]), np.array([37.95, 37.95]), color=C_SLATE, lw=1.08, ls="-", zorder=5, halo_extra=1.32)
    _halo_rounded_conduit(ax, [(x_b23, 37.95), (x_b23, 52.1), (73.95, 52.1)], color=C_ORANGE, lw=1.08, ls="-", radius=0.75, zorder=5, halo_extra=1.32)
    _halo_line(ax, np.array([x_b23, x_b23]), np.array([37.95, 33.7]), color=C_BLUE, lw=1.08, ls="-", zorder=5, halo_extra=1.32)
    _halo_rounded_conduit(ax, [(x_b23, 33.7), (x_b23, 16.9), (73.95, 16.9)], color=C_TEAL, lw=1.08, ls="-", radius=0.75, zorder=5, halo_extra=1.32)
    ax.scatter([x_b23], [37.95], s=22, fc="#FFFFFF", ec=C_SLATE, lw=0.75, zorder=8)
    ax.scatter([x_b23], [37.95], s=6, fc=C_SLATE, ec="none", zorder=8.2)
    ax.scatter([x_b23], [33.7], s=16, fc="#FFFFFF", ec=C_BLUE, lw=0.70, zorder=8)
    ax.scatter([x_b23], [33.7], s=4.5, fc=C_BLUE, ec="none", zorder=8.2)
    _add_round_box(
        ax, box_records, 70.60, 44.0, 3.20, 2.15,
        fc="#FFFFFF", ec=C_ORANGE, lw=0.50, rounding=0.28, shadow=True, zorder=8, track_id="bus_gradv",
        grad_tb=("#FFFFFF", "#FFF1E0"),
    )
    _add_text(ax, text_records, 72.20, 45.08, r"$\nabla_x\hat{V}_\Phi$", fontsize=3.95, parent_box="bus_gradv", zorder=9)
    _add_round_box(
        ax, box_records, 70.80, 24.3, 2.80, 2.10,
        fc="#FFFFFF", ec=C_BLUE, lw=0.50, rounding=0.28, shadow=True, zorder=8, track_id="bus_vhat",
        grad_tb=("#FFFFFF", "#E8F2FF"),
    )
    _add_text(ax, text_records, 72.20, 25.35, r"$\hat{V}_\Phi$", fontsize=4.10, parent_box="bus_vhat", zorder=9)
    _add_arrow(ax, (73.75, 52.1), (74.80, 52.1), color=C_ORANGE, lw=1.08, ms=6.2)
    _add_arrow(ax, (x_b23, 33.7), (74.80, 33.7), color=C_BLUE, lw=1.08, ms=6.2)
    _add_arrow(ax, (73.75, 16.9), (74.80, 16.9), color=C_TEAL, lw=1.08, ms=6.2)
    _draw_port(ax, 74.95, 52.1, C_ORANGE, zorder=8)
    _draw_port(ax, 74.95, 33.7, C_BLUE, zorder=8)
    _draw_port(ax, 74.95, 16.9, C_TEAL, zorder=8)

    # Delicate Online/Offline editorial separator hairline at y = 6.85 broken cleanly around vertical feedback conduits
    for sx_sep0, sx_sep1 in ((1.20, 12.80), (15.40, 49.20), (51.80, 92.05), (94.65, 98.80)):
        ax.plot([sx_sep0, sx_sep1], [6.85, 6.85], color="#CBD5E1", lw=0.45, ls="--", alpha=0.80, zorder=1.5)

    # Bottom Signal & Regime Key card balancing left corner (x: 0.75..12.50, y: 1.45..5.45)
    _add_round_box(
        ax, box_records, 0.75, 1.45, 11.75, 4.00,
        fc="#FFFFFF", ec=C_SLATE, lw=0.65, rounding=0.42, shadow=True, left_stripe=C_SLATE, stripe_w=0.36, zorder=6, track_id="s_rail_key",
        grad_lr=("#F1F5F9", "#FFFFFF"),
    )
    _add_arrow(ax, (1.40, 4.18), (3.00, 4.18), color=C_SLATE, lw=1.05, ms=4.8, zorder=7)
    _add_text(ax, text_records, 3.20, 4.18, "Online forward pass", fontsize=3.95, ha="left", parent_box="s_rail_key")
    _add_arrow(ax, (1.40, 2.68), (3.00, 2.68), color=C_ORANGE, lw=0.95, ls="--", ms=4.8, zorder=7)
    _add_text(ax, text_records, 3.20, 2.68, "Offline Phase-2 loop", fontsize=3.95, ha="left", parent_box="s_rail_key")

    # Symmetrical dashed offline training feedback bus in open bottom gutter (y = 3.45)
    y_bus = 3.45
    _draw_port(ax, 93.35, 8.40, C_ORANGE, zorder=8)
    ax.plot([93.35, 93.35], [8.10, 6.00], color="#FFFFFF", lw=2.05, ls="-", solid_capstyle="round", zorder=4.5)
    _add_arrow(ax, (93.35, 8.10), (93.35, 5.55), color=C_ORANGE, lw=0.95, ls="--", ms=5.8, zorder=5)
    ax.plot([87.55, 85.65], [y_bus, y_bus], color="#FFFFFF", lw=2.05, ls="-", solid_capstyle="round", zorder=4.5)
    _add_arrow(ax, (87.55, y_bus), (85.20, y_bus), color=C_ORANGE, lw=0.95, ls="--", ms=5.8, zorder=5)
    ax.plot([54.45, 47.10], [y_bus, y_bus], color="#FFFFFF", lw=2.05, ls="-", solid_capstyle="round", zorder=4.5)
    _add_arrow(ax, (54.45, y_bus), (46.65, y_bus), color=C_ORANGE, lw=0.95, ls="--", ms=5.8, zorder=5)
    _halo_rounded_conduit(ax, [(17.55, y_bus), (14.10, y_bus), (14.10, 7.35)], color=C_ORANGE, lw=0.95, ls="--", radius=0.80, zorder=4, halo_extra=1.10)
    ax.scatter([50.50], [y_bus], s=20, fc="#FFFFFF", ec=C_ORANGE, lw=0.72, zorder=8)
    ax.scatter([50.50], [y_bus], s=5.5, fc=C_ORANGE, ec="none", zorder=8.2)
    ax.plot([50.50, 50.50], [y_bus, 7.80], color="#FFFFFF", lw=2.05, ls="-", solid_capstyle="round", zorder=4.5)
    _add_arrow(ax, (50.50, y_bus), (50.50, 8.25), color=C_ORANGE, lw=0.95, ls="--", ms=6.0)
    _add_arrow(ax, (14.10, 7.15), (14.10, 8.25), color=C_ORANGE, lw=0.95, ls="--", ms=6.0)
    _draw_port(ax, 50.50, 8.40, C_ORANGE, zorder=8)
    _draw_port(ax, 14.10, 8.40, C_ORANGE, zorder=8)

    _add_round_box(
        ax, box_records, 17.55, 1.45, 29.00, 4.00,
        fc="#FFFBEB", ec=C_ORANGE, lw=0.72, rounding=0.42, shadow=True, left_stripe=C_ORANGE, stripe_w=0.40, zorder=6, track_id="s_rail_tube",
        grad_lr=("#FFEFD6", "#FFFDF7"),
    )
    _add_text(
        ax, text_records, 32.20, 3.45,
        r"Phase-2 Corridor States $(\tilde{X}_s, t) \sim \mathcal{B}_{\mathrm{tube}}$",
        fontsize=4.80, parent_box="s_rail_tube",
    )

    _add_round_box(
        ax, box_records, 54.45, 1.45, 30.65, 4.00,
        fc="#FFFBEB", ec=C_ORANGE, lw=0.72, rounding=0.42, shadow=True, left_stripe=C_ORANGE, stripe_w=0.40, zorder=6, track_id="s_rail_loss",
        grad_lr=("#FFEFD6", "#FFFDF7"),
    )
    _add_text(
        ax, text_records, 69.95, 3.45,
        r"Offline Split-STDE Update $\nabla_\Phi(\mathcal{L}_{\mathrm{PDE}} + \mathcal{L}_{\mathrm{sheet}} + \lambda_{\mathrm{IC}}\mathcal{L}_{\mathrm{IC}})$",
        fontsize=4.65, parent_box="s_rail_loss",
    )

    # Right corner EMA Teacher harvest card balancing left Signal & Regime Key (x: 87.55..99.15, y: 1.45..5.45)
    _add_round_box(
        ax, box_records, 87.55, 1.45, 11.60, 4.00,
        fc="#FFFBEB", ec=C_ORANGE, lw=0.68, rounding=0.42, shadow=True, left_stripe=C_ORANGE, stripe_w=0.36, zorder=6, track_id="s_rail_ema",
        grad_lr=("#FFEFD6", "#FFFDF7"),
    )
    _add_text(ax, text_records, 93.53, 4.22, "EMA 0.992 Teacher", fontsize=3.95, parent_box="s_rail_ema")
    _add_text(ax, text_records, 93.53, 2.62, r"harvests $\mathcal{B}_{\mathrm{tube}}$ rollouts", fontsize=3.95, parent_box="s_rail_ema")


def generate_fig1_architecture(results_dir: Path, out_dir: Path, lat_lo: float, lat_hi: float) -> None:
    """Generate full-width 6.50 x 4.36 in native LaTeX TikZ architectural blueprint (Figure 3)."""
    _ = (lat_lo, lat_hi)
    from plot_paper_schematics import _compile_tikz_figure, _tikz_preamble  # noqa: E402

    def _coords(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(f"({float(xv):.4f},{float(yv):.4f})" for xv, yv in zip(xs, ys))

    # Mini-curve coordinates inside 1b (monotone tanh & macro-masked RFF)
    s_u = np.linspace(-1.0, 1.0, 33)
    tanh_x = 1.40 + 0.76 * s_u
    tanh_y1 = 5.36 + 0.24 * np.tanh(2.1 * s_u)
    tanh_y2 = 5.36 + 0.24 * np.tanh(1.1 * (s_u + 0.15))
    rff_x = 3.74 + 0.76 * s_u
    rff_y1 = 5.36 + 0.18 * np.cos(4.6 * s_u)
    rff_y2 = 5.36 + 0.13 * np.sin(3.4 * s_u)

    # Mini-curve coordinates inside 2a (Caustic ridge V1, V2 -> smooth LSE)
    xs_c = np.linspace(-1.0, 1.0, 49)
    eps_c = 0.20
    v1 = 0.56 - 0.36 * xs_c - 0.06 * xs_c**2
    v2 = 0.56 + 0.36 * xs_c - 0.06 * xs_c**2
    v_lse = -eps_c * np.log(0.5 * np.exp(-v1 / eps_c) + 0.5 * np.exp(-v2 / eps_c))
    cx = 9.82 + 0.72 * xs_c
    cy_v1 = 7.42 + 1.46 * v1
    cy_v2 = 7.42 + 1.46 * v2
    cy_lse = 7.42 + 1.46 * v_lse
    cy_kink = 7.42 + 1.46 * 0.56
    cy_lse0 = 7.42 + 1.46 * float(v_lse[24])

    # Mini-curve coordinates inside 3b (Mode A FPFT density) & 3c (Mode B IS band)
    t_m = np.linspace(0.0, 1.0, 37)
    fpft_x = 14.34 + 1.66 * t_m
    fpft_ref = 5.10 + 1.24 * np.exp(-((t_m - 0.68) / 0.25) ** 2)
    fpft_hat = 5.10 + 1.24 * np.exp(-((t_m - 0.69) / 0.245) ** 2)
    fpft_fill = _coords(fpft_x, fpft_hat) + " " + f"({float(fpft_x[-1]):.4f},5.1000) ({float(fpft_x[0]):.4f},5.1000)"

    is_x = 14.34 + 1.66 * t_m
    env = 0.42 * np.exp(-2.8 * t_m) + 0.04
    rng_m = np.random.default_rng(7)
    is_mean = 3.08 + 0.22 * env * np.sin(14.0 * t_m + 0.4) + 0.06 * env * rng_m.normal(size=t_m.size)
    is_hi = 3.08 + env
    is_lo = 3.08 - env
    is_band = _coords(is_x, is_hi) + " " + _coords(is_x[::-1], is_lo[::-1])

    h_cm = 11.32
    tex_body = r"""
\begin{document}
\noindent\begin{tikzpicture}[x=1cm,y=1cm]
\begin{pgfinterruptboundingbox}

% ==================== THREE-COLUMN HEADERS ====================
\node[head] at (0.36,10.98) {(I) Multiscale conditioning};
\node[head] at (5.48,10.98) {(II) Caustic LSE operator \& split STDE};
\node[head] at (11.56,10.98) {(III) Corridor \& dual inference};

% ==================== COLUMN I: MULTISCALE CONDITIONING ====================
% --- 1a: Cole-Hopf Branch MLP ---
\draw[black!24,line width=0.38pt] (0.36,10.16)--(4.84,10.16);
\node[tinytext,anchor=west] at (0.36,10.35) {\textbf{1a. Cole--Hopf branch MLP}};
\node[tinytext,anchor=east] at (4.84,10.35) {$\tilde{\boldsymbol{\xi}}\in\mathbb{R}^{d_\xi}$};

\node[tinytext,inner xsep=0.7mm,inner ysep=0.8mm] (br_in) at (0.70,8.79) {$\tilde{\boldsymbol{\xi}}$};
\node[fwbox,draw=black!60,line width=0.42pt,text width=1.18cm,inner xsep=0.8mm,inner ysep=0.8mm] (br_mlp) at (2.02,8.79) {Branch MLP\\$\phi_{\mathrm{br}}(\tilde{\boldsymbol{\xi}})$};
\node[tinytext,align=center,text width=1.34cm,inner xsep=0.6mm,inner ysep=0.6mm] (br_coef) at (3.92,9.34) {$\mathbf{b}_m,\,b_{0,m},\,\boldsymbol{\ell}$};
\node[tinytext,align=center,text width=1.34cm,inner xsep=0.6mm,inner ysep=0.6mm] (br_gate) at (3.92,8.22) {gates $(\mathbf{c}_u,\mathbf{c}_v)$};

\draw[arr,black!80] (br_in.east)--(br_mlp.west);
\draw[arr,black!80] (br_mlp.east) -- ++(0.20,0) |- (br_coef.west);
\draw[arr,black!80] (br_mlp.east) -- ++(0.20,0) |- (br_gate.west);

% Gate tap routed down clear lane x = 4.90 directly into g^(l) in 1b
\draw[arr,mteal,line width=0.72pt] (br_gate.east) -- (4.90,8.22) -- (4.90,3.06) -- (4.58,3.06);
\node[tinytext,fill=white,inner sep=0.7pt,anchor=center] at (4.90,7.58) {\rotatebox{90}{gate tap}};

% --- 1b: Split gated trunk ---
\draw[black!24,line width=0.38pt] (0.36,6.96)--(4.76,6.96);
\node[tinytext,anchor=west] at (0.36,7.15) {\textbf{1b. Split gated trunk}};
\node[tinytext,anchor=east] at (4.76,7.15) {$\boldsymbol{\tau}(x,t)$};

% Coordinate vector z (frameless)
\node[font=\fontsize{5.9}{7.1}\selectfont] (z_vec) at (2.60,6.56) {$\mathbf{z}=[\tilde{x},\psi_{\partial D},\psi_{\partial D}/\sqrt{\varepsilon},r_\perp^2,t/T,\log t,t_{\min}/t]$};

% Clean T-fork from z to Monotone tanh & Macro-masked RFF
\draw[wire,black!75] (2.56,6.36)--(2.56,6.18);
\draw[wire,black!75] (1.40,6.18)--(3.74,6.18);
\draw[arr,black!75] (1.40,6.18)--(1.40,6.00);
\draw[arr,black!75] (3.74,6.18)--(3.74,6.00);

% Monotone tanh & Macro-masked RFF motifs (frameless)
\node[tinytext] at (1.40,5.85) {\textbf{Monotone $\tanh$}};
\draw[mathaxis] (0.62,5.10)--(2.18,5.10);
\draw[mathaxis] (0.62,5.10)--(0.62,5.64);
\draw[black!45,densely dashed,line width=0.62pt] plot coordinates {@TANH_Y2@};
\draw[mteal,line width=0.95pt] plot coordinates {@TANH_Y1@};
\node[tinytext] at (1.40,4.82) {boundary-scaled};

\node[tinytext] at (3.74,5.85) {\textbf{Macro-masked RFF}};
\draw[mathaxis] (2.96,5.10)--(4.52,5.10);
\draw[mathaxis] (2.96,5.10)--(2.96,5.64);
\draw[black!45,densely dashed,line width=0.62pt] plot coordinates {@RFF_Y2@};
\draw[mteal,line width=0.95pt] plot coordinates {@RFF_Y1@};
\node[tinytext] at (3.74,4.82) {macro-only harmonics};

% Direct sum junction -> Gated residual highway (frameless)
\draw[wire,fill=white] (2.56,4.28) circle[radius=0.16cm];
\node[tinytext] at (2.56,4.28) {$\oplus$};
\draw[arr,black!75] (1.40,4.66) |- (2.40,4.28);
\draw[arr,black!75] (3.74,4.66) |- (2.72,4.28);
\draw[arr,mteal] (2.56,4.12)--(2.56,3.84);

\node[font=\fontsize{6.1}{7.3}\selectfont] at (2.56,3.64) {\textbf{Gated highway} ($\ell=1,\dots,L,\;\alpha_\ell^{(0)}=0$)};
\draw[black!18,line width=0.30pt] (0.44,3.42)--(4.68,3.42);
\node[font=\fontsize{5.9}{7.2}\selectfont] (g_eq) at (2.56,3.06) {$\mathbf{g}^{(\ell)}=\mathbf{f}^{(\ell)}\odot\mathbf{u}(\mathbf{c}_u)+(1-\mathbf{f}^{(\ell)})\odot\mathbf{v}(\mathbf{c}_v)$};
\node[font=\fontsize{5.45}{6.55}\selectfont] (h_eq) at (2.50,2.50) {$\mathbf{h}^{(\ell)}=\alpha_\ell\tanh(W_{2,\ell}\mathbf{g}^{(\ell)}+\mathbf{b}_{2,\ell})+(1-\alpha_\ell)\mathbf{h}^{(\ell-1)}$};

% ==================== COLUMN II: CAUSTIC LSE & SPLIT STDE ====================
% --- 2a: Shared-core M-head Boltzmann LSE ---
\draw[black!24,line width=0.38pt] (5.48,10.16)--(10.98,10.16);
\node[tinytext,anchor=west] at (5.48,10.35) {\textbf{2a. Shared-core $M$-head LSE}};
\node[tinytext,anchor=east] at (10.98,10.35) {$M\geq 2$ sheets};

% Left subcolumn (5.60..8.34): shared core + M heads -> ansatz -> hard BC
\node[tinytext] at (7.02,9.62) {$\boldsymbol{\tau}_{\mathrm{sh}}\oplus\boldsymbol{\tau}_{\mathrm{res},m}$};
\fill[white] (5.60,8.78) rectangle (6.72,9.32);
\draw[black!55,line width=0.40pt] (5.60,8.78) rectangle (6.72,9.32);
\node[font=\fontsize{6.4}{7.6}\selectfont] at (6.16,9.05) {Core $\boldsymbol{\tau}_{\mathrm{sh}}$};
\draw[wire,black!75] (6.72,9.05)--(6.80,9.05);
\draw[wire,fill=white] (6.92,9.05) circle[radius=0.12cm];
\node[font=\fontsize{6.0}{7.2}\selectfont] at (6.92,9.05) {$\oplus$};
\draw[wire,black!75] (7.04,9.05)--(7.12,9.05);

% Explicit M-head blocks
\fill[white] (7.12,8.78) rectangle (7.38,9.32);
\draw[black!55,line width=0.40pt] (7.12,8.78) rectangle (7.38,9.32);
\node[font=\fontsize{6.2}{7.2}\selectfont] at (7.25,9.05) {$1$};
\fill[white] (7.44,8.78) rectangle (7.70,9.32);
\draw[black!55,line width=0.40pt] (7.44,8.78) rectangle (7.70,9.32);
\node[font=\fontsize{6.2}{7.2}\selectfont] at (7.57,9.05) {$2$};
\fill[white] (7.76,8.78) rectangle (8.02,9.32);
\draw[black!55,line width=0.40pt] (7.76,8.78) rectangle (8.02,9.32);
\node[font=\fontsize{6.2}{7.2}\selectfont] at (7.89,9.05) {$\cdots$};
\fill[white] (8.08,8.78) rectangle (8.34,9.32);
\draw[black!55,line width=0.40pt] (8.08,8.78) rectangle (8.34,9.32);
\node[font=\fontsize{6.2}{7.2}\selectfont] at (8.21,9.05) {$M$};

\node[font=\fontsize{5.6}{8.8}\selectfont,align=center] (vm_eq) at (7.10,7.93) {$V_m = \psi_{\partial D}(x)\,\mathrm{softplus}(g_{\Phi,m} + s_0)$\\$g_{\Phi,m} = \langle\mathbf{b}_m,\boldsymbol{\tau}_m\rangle + b_{0,m}$};
\draw[arr,mteal] (6.92,8.93)--(6.92,8.32);

\node[font=\fontsize{6.1}{7.3}\selectfont] at (7.10,7.00) {Hard BC: $\psi_{\partial D}\equiv 0\Rightarrow\hat{P}_f\equiv 1$};
\draw[arr,mteal] (6.92,7.52)--(6.92,7.18);

% Right subcolumn (8.76..10.88): pure-math Caustic ridge motif (frameless)
\node[font=\fontsize{6.1}{7.3}\selectfont] at (9.66,9.56) {\textbf{Caustic} ($V_1,V_2\to\hat{V}_\Phi$)};
\draw[mathaxis] (8.92,7.42)--(10.74,7.42);
\draw[mathaxis] (8.92,7.42)--(8.92,9.24);
\draw[black!55,densely dashed,line width=0.45pt] (9.04,7.42)--(9.04,9.10) (10.58,7.42)--(10.58,9.10);
\draw[mgrey,densely dotted,line width=0.45pt] (9.82,7.42)--(9.82,9.16);
\draw[black!65,densely dashed,line width=0.88pt] plot coordinates {@CX_V1@};
\draw[morange,densely dashed,line width=0.88pt] plot coordinates {@CX_V2@};
\draw[white,line width=2.25pt] plot coordinates {@CX_LSE@};
\draw[mteal,line width=1.18pt] plot coordinates {@CX_LSE@};
\draw[fill=mteal,draw=white,line width=0.45pt] (9.82,@CY_LSE0@) circle[radius=1.35pt];
\node[tinytext] at (9.22,9.02) {$V_1$};
\node[tinytext] at (10.42,9.02) {$V_2$};
\node[tinytext] at (9.82,7.88) {$\hat{V}_\Phi$};
\node[font=\fontsize{6.1}{7.3}\selectfont] at (9.82,6.98) {$\gamma_m(x)$ switch};

% Equation lines 2a (clean open typography, thin hairline)
\draw[black!18,line width=0.30pt] (5.52,6.68)--(10.88,6.68);
\draw[arr,mteal] (8.20,6.84)--(8.20,6.54);
\node[font=\fontsize{6.2}{7.4}\selectfont,align=center] (vhat_eq) at (8.20,6.34) {$\hat{V}_\Phi = -\varepsilon\log\sum_{m=1}^M \pi_m e^{-V_m/\varepsilon}$};
\node[font=\fontsize{6.2}{7.4}\selectfont,align=center] (prop1_eq) at (8.20,5.84) {Prop.~1: $\mathcal{R}_{\mathrm{HJB}}[\hat{V}_\Phi] = \sum_{m=1}^M \gamma_m\mathcal{R}_{\mathrm{HJB}}[V_m]$};

% --- 2b: Split Rademacher-Sigma STDE ---
\draw[black!24,line width=0.38pt] (5.48,4.96)--(10.98,4.96);
\node[tinytext,anchor=west] at (5.48,5.15) {\textbf{2b. Split Rademacher--$\Sigma$ STDE}};
\node[tinytext,anchor=east] at (10.98,5.15) {$K$ sweeps};

% Offline residual fork from Prop. 1 into R_{K/2}^(A) and R_{K/2}^(B)
\draw[white,line width=2.4pt] (9.48,5.08)--(9.48,4.86);
\draw[wire,black!75,densely dashed,line width=0.68pt] (9.48,5.64)--(9.48,4.80);
\draw[wire,black!75,densely dashed,line width=0.68pt] (8.71,4.80)--(10.25,4.80);
\draw[arr,black!75,densely dashed,line width=0.68pt] (8.71,4.80)--(8.71,4.64);
\draw[arr,black!75,densely dashed,line width=0.68pt] (10.25,4.80)--(10.25,4.64);

% Left motif: anisotropic D_Sigma ellipsoid with bipolar Z = Sigma*eta probes (frameless)
\node[font=\fontsize{6.1}{7.2}\selectfont] at (6.72,4.58) {$D_\Sigma = \Sigma\Sigma^\top,\;\boldsymbol{\eta}\in\{\pm 1\}^q$};
\begin{scope}[shift={(6.72,3.88)},rotate=20]
  \draw[black!60,line width=0.52pt] (0,0) ellipse (0.80cm and 0.38cm);
  \draw[arr,mteal,line width=0.72pt] (0,0)--(0.64,0.15);
  \draw[arr,mteal,line width=0.72pt] (0,0)--(-0.64,-0.15);
  \draw[arr,black!65,densely dashed,line width=0.68pt] (0,0)--(0.40,-0.25);
  \draw[arr,black!65,densely dashed,line width=0.68pt] (0,0)--(-0.40,0.25);
  \fill[black] (0,0) circle[radius=1.15pt];
\end{scope}
\node[tinytext] at (6.72,3.18) {$\mathbf{v}=\Sigma\boldsymbol{\eta}\;(Z^{(A)}\!\perp Z^{(B)})$};

% Probe vectors arrow feeding R_{K/2}^(A/B) from ellipsoid upper-right boundary
\draw[arr,black!75,densely dashed,line width=0.68pt] (7.48,4.18)--(8.08,4.18);

% Right motif: orthogonal probe banks -> tensor product
\fill[white] (8.10,4.06) rectangle (9.32,4.62);
\draw[black!55,line width=0.40pt] (8.10,4.06) rectangle (9.32,4.62);
\node[tinytext] at (8.71,4.34) {$\mathcal{R}_{K/2}^{(A)}$};
\node[tinytext] at (9.48,4.34) {$\perp$};
\fill[white] (9.64,4.06) rectangle (10.86,4.62);
\draw[black!55,line width=0.40pt] (9.64,4.06) rectangle (10.86,4.62);
\node[tinytext] at (10.25,4.34) {$\mathcal{R}_{K/2}^{(B)}$};

\draw[wire,fill=white] (9.48,3.52) circle[radius=0.16cm];
\node[tinytext] at (9.48,3.52) {$\otimes$};
\draw[arr,mteal] (8.71,4.06) |- (9.32,3.52);
\draw[arr,black!70] (10.25,4.06) |- (9.64,3.52);
\node[tinytext] at (9.48,3.14) {Unbiased $\mathbb{E}[\cdot]=\mathcal{R}_{\mathrm{HJB}}^2$};
\draw[arr,black!75,densely dashed,line width=0.68pt] (9.48,2.96)--(9.48,2.68);

% Equation line 2b (frameless)
\draw[black!18,line width=0.30pt] (5.56,2.80)--(10.86,2.80);
\node[font=\fontsize{6.0}{7.2}\selectfont] (lpde_eq) at (8.21,2.48) {$\mathcal{L}_{\mathrm{PDE}}=\mathbb{E}[w_{\mathrm{det}}^2\,\mathcal{R}_{K/2}^{(A)}\mathcal{R}_{K/2}^{(B)}],\; \mathbb{E}_Z[\widehat{\mathcal{D}}_{m,K}]=\mathrm{tr}(D_\Sigma\nabla_x^2 V_m)$};

% ==================== COLUMN III: CORRIDOR & DUAL INFERENCE ====================
% --- 3a: Phase-2 Doob-Girsanov corridor ---
\draw[black!24,line width=0.38pt] (11.56,10.16)--(16.22,10.16);
\node[tinytext,anchor=west] at (11.56,10.35) {\textbf{3a. Phase-2 Doob--Girsanov corridor}};

% Mini oblique tube to dD (no gradient/tint/hatch)
\draw[mathaxis] (11.94,8.34)--(15.94,8.34);
\draw[mathaxis] (11.94,8.34)--(11.94,9.76);
\draw[wire,black!85,line width=0.65pt] (11.94,9.52)--(15.78,9.52);
\node[tinytext,anchor=west] at (12.02,9.32) {$\partial D$};
\draw[mteal!80,densely dashed,line width=0.52pt] (11.94,8.58) .. controls (13.16,8.68) and (14.16,9.02) .. (14.88,9.52);
\draw[mteal!80,densely dashed,line width=0.52pt] (11.94,8.44) .. controls (13.42,8.52) and (14.60,8.88) .. (15.32,9.52);
\draw[mteal,line width=1.02pt] (11.94,8.51) .. controls (13.28,8.60) and (14.38,8.95) .. (15.10,9.52);
\foreach \px/\py in {12.64/8.57,13.42/8.68,14.14/8.90,14.72/9.22}{
  \draw[fill=mteal,draw=white,line width=0.30pt] (\px,\py) circle[radius=1.05pt];
}
\node[tinytext,black!55] at (12.88,9.18) {$\times$};
\node[tinytext,black!55] at (15.46,8.74) {$\times$};
\draw[fill=white,draw=mteal,line width=0.60pt] (11.94,8.51) circle[radius=1.20pt];
\node[tinytext,anchor=east,inner sep=0.5pt] at (11.88,8.51) {$x_0$};
\node[tinytext,anchor=south] at (14.22,8.50) {$\tilde{\mathbb{P}}$ tube};

\node[tinytext] (ftilde_eq) at (13.89,7.88) {$\tilde{f} = f - D_\Sigma\nabla_x\hat{V}_\Phi,\quad \hat{V}_\Phi/\varepsilon\leq c_{\max}$};

% --- 3b: Mode A single-pass surrogate (formulas LEFT -> plot RIGHT) ---
\draw[black!24,line width=0.38pt] (11.56,6.74)--(16.22,6.74);
\node[tinytext,anchor=west] at (11.56,6.93) {\textbf{3b. Mode A: single-pass surrogate}};

% Left formula expressions (frameless)
\node[tinytext] at (12.78,6.30) {$\hat{P}_f = e^{-\hat{V}_\Phi/\varepsilon}$};
\node[tinytext] at (12.78,5.76) {$\hat{f}_{\tau_D}(t) = \partial_t\hat{P}_f$};
\node[tinytext] at (12.78,5.22) {zero rollouts};
\draw[arr,mteal,line width=0.72pt] (13.78,5.76)--(14.22,5.76);

% Right mini FPFT density
\draw[mathaxis] (14.34,5.10)--(16.10,5.10);
\draw[mathaxis] (14.34,5.10)--(14.34,6.52);
\draw[mteal,line width=1.05pt] plot coordinates {@FPFT_HAT@};
\draw[black,densely dashed,line width=0.72pt] plot coordinates {@FPFT_REF@};
\node[tinytext,anchor=south west] at (14.44,6.12) {$\hat{f}_{\tau_D}(t)$};

% --- 3c: Mode B Gobet-shifted IS (formulas LEFT -> plot RIGHT) ---
\draw[black!24,line width=0.38pt] (11.56,4.02)--(16.22,4.02);
\node[tinytext,anchor=west] at (11.56,4.21) {\textbf{3c. Mode B: Gobet-shifted IS}};

% Left formula expressions (frameless)
\node[font=\fontsize{6.1}{7.2}\selectfont] at (12.78,3.62) {$d_{\mathrm{eff}} = 0.5826\,\sigma_n\sqrt{\varepsilon\Delta t}$};
\node[tinytext] at (12.78,3.08) {$\hat{P}_f^{\mathrm{IS}}\pm\mathrm{SE}$ via $\hat{Y}_i$};
\node[tinytext] at (12.78,2.52) {$\mathrm{Var}_{\tilde{\mathbb{P}}}(\hat{Y})\ll\mathrm{Var}_{\mathrm{CMC}}$};
\draw[arr,mteal,line width=0.72pt] (13.86,3.08)--(14.22,3.08);

% Right mini IS convergence funnel
\draw[mathaxis] (14.34,2.40)--(16.10,2.40);
\draw[mathaxis] (14.34,2.40)--(14.34,3.82);
\fill[mteal!12] plot coordinates {@IS_BAND@} -- cycle;
\draw[black,line width=0.72pt] (14.34,3.08)--(16.00,3.08);
\draw[mteal,line width=0.95pt] plot coordinates {@IS_MEAN@};
\node[tinytext,anchor=south west] at (14.40,3.44) {$P_f$};
\node[tinytext,anchor=south east] at (16.04,2.44) {$N_{\mathrm{IS}}$};

% ==================== INTER-COLUMN ORTHOGONAL CONDUITS ====================
% I -> II: branch coefficients (b_m, b_{0,m}, ell) -> g_{Phi,m} & Vhat_Phi (lane x = 5.38)
\draw[wire,black!80,line width=0.74pt] (br_coef.east) -- (5.38,9.34) -- (5.38,6.34);
\draw[arr,black!80,line width=0.74pt] (5.38,7.77)--(5.84,7.77);
\draw[arr,black!80,line width=0.74pt] (5.38,6.34)--(6.52,6.34);
\node[tinytext,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=0.6pt] at (5.38,7.06) {\rotatebox{90}{$\mathbf{b}_m,\boldsymbol{\ell}$}};

% I -> II: trunk output h^(l) -> Core tau_sh (lane x = 5.14, white-halo jump over x = 5.38 at y = 9.05)
\draw[wire,mteal,line width=0.80pt] (4.76,2.50)--(5.14,2.50)--(5.14,9.05);
\draw[white,line width=2.8pt] (5.26,9.05)--(5.50,9.05);
\draw[arr,mteal,line width=0.80pt] (5.14,9.05)--(5.58,9.05);
\node[tinytext,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=0.8pt] at (5.14,5.78) {$\boldsymbol{\tau}$};

% II -> III: single source at Vhat_Phi (y = 6.34) -> bus x = 11.26
\draw[wire,mteal,line width=0.80pt] (9.86,6.34)--(11.26,6.34);
% Offline branch UP -> 3a tilde{f} equation
\draw[arr,black!75,densely dashed,line width=0.75pt] (11.26,6.34)--(11.26,7.88)--(11.98,7.88);
\node[font=\fontsize{5.8}{6.8}\selectfont,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=0.9pt] at (11.26,7.42) {$\nabla_x\hat{V}_\Phi$};
% Online branch -> 3b Mode A formulas (aligned on y = 5.76 centerline)
\draw[wire,mteal,line width=0.80pt] (11.26,6.34)--(11.26,5.76);
\draw[arr,mteal,line width=0.80pt] (11.26,5.76)--(11.74,5.76);
% Online branch -> 3c Mode B formulas (aligned on y = 3.08 centerline)
\draw[arr,mteal,line width=0.80pt] (11.26,5.76)--(11.26,3.08)--(11.70,3.08);
\node[font=\fontsize{5.8}{6.8}\selectfont,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=0.8pt] at (11.26,4.52) {$\nabla_x\hat{V}_\Phi$};

% ==================== BOTTOM OFFLINE PHASE-2 FEEDBACK RAIL ====================
\draw[black!18,line width=0.35pt] (0.36,1.94)--(16.22,1.94);

% Legend (bottom-left, clean borderless)
\draw[arr,mteal,line width=0.78pt] (0.44,1.44)--(0.90,1.44);
\node[tinytext,anchor=west] at (0.98,1.44) {Online forward pass};
\draw[arr,black!75,densely dashed,line width=0.75pt] (0.44,1.10)--(0.90,1.10);
\node[tinytext,anchor=west] at (0.98,1.10) {Offline Phase-2 loop};

% Loop A: L_PDE flows DOWN -> Offline Split-STDE Update -> updates trainable weights Phi
\node[font=\fontsize{6.2}{8.4}\selectfont,align=center] (upd_node) at (8.21,1.28) {\textbf{Offline Split-STDE Update}\\$\Phi \leftarrow \Phi - \alpha_{\mathrm{lr}}\nabla_\Phi(\mathcal{L}_{\mathrm{PDE}}+\mathcal{L}_{\mathrm{sheet}}+\mathcal{L}_{\mathrm{aux}})$};
\draw[arr,black!75,densely dashed,line width=0.78pt] (8.21,2.24)--(8.21,1.68);
\draw[arr,black!75,densely dashed,line width=0.78pt] (upd_node.west)--(4.26,1.28)--(4.26,2.24);
\node[tinytext,fill=white,inner sep=0.7pt] at (5.00,1.48) {updates $\Phi$};

% Loop B: 3a tube -> Live-Policy Refresh -> bottom return lane -> left margin -> z input of 1b
\node[font=\fontsize{6.2}{8.4}\selectfont,align=center] (ref_node) at (14.24,1.28) {\textbf{Live-Policy Refresh} (live $\Phi$)\\harvests $(\tilde{X}_s,t)\in\mathcal{B}_{\mathrm{tube}}$};
\draw[arr,black!75,densely dashed,line width=0.78pt] (15.86,8.90)--(16.34,8.90)--(16.34,1.28)--(ref_node.east);
\draw[arr,black!75,densely dashed,line width=0.78pt] (ref_node.south)--(14.24,0.44)--(0.14,0.44)--(0.14,6.56)--(0.44,6.56);
\node[font=\fontsize{6.0}{7.2}\selectfont,fill=white,fill opacity=1.0,text opacity=1.0,inner sep=1.2pt] at (7.40,0.44) {Phase-2 corridor states $(\tilde{X}_s,t)\sim\mathcal{B}_{\mathrm{tube}}$};

% Bottom footer removed (caption owned by LaTeX)

\end{pgfinterruptboundingbox}
\useasboundingbox (0,0) rectangle (16.51,@H_CM@);
\end{tikzpicture}
\end{document}
"""
    repls = {
        "@TANH_Y2@": _coords(tanh_x, tanh_y2),
        "@TANH_Y1@": _coords(tanh_x, tanh_y1),
        "@RFF_Y2@": _coords(rff_x, rff_y2),
        "@RFF_Y1@": _coords(rff_x, rff_y1),
        "@CX_V1@": _coords(cx, cy_v1),
        "@CX_V2@": _coords(cx, cy_v2),
        "@CX_LSE@": _coords(cx, cy_lse),
        "@CY_LSE0@": f"{cy_lse0:.4f}",
        "@FPFT_HAT@": _coords(fpft_x, fpft_hat),
        "@FPFT_REF@": _coords(fpft_x, fpft_ref),
        "@IS_BAND@": is_band,
        "@IS_MEAN@": _coords(is_x, is_mean),
        "@H_CM@": f"{h_cm:.2f}",
    }
    for k_r, v_r in repls.items():
        tex_body = tex_body.replace(k_r, v_r)
    tex_src = _tikz_preamble(h_cm) + tex_body

    pdf_path, png_path = _compile_tikz_figure(tex_src, "fig1_overview", results_dir, out_dir)
    print(f"Saved Figure 3 (Architecture): {pdf_path} and {png_path}")



def generate_fig2_empirical(
    results_dir: Path,
    out_dir: Path,
    tail_data: dict[str, dict[str, tuple[float, float]]],
    is_cert: dict[str, dict[str, object]],
) -> None:
    """Generate digit-free native LaTeX TikZ/PGFPlots Figure 2 (exact 6.50 in width)."""
    import os
    import re
    import shutil
    import subprocess
    import fitz
    from plot_paper_schematics import _tikz_math_size_floor  # noqa: E402

    math_floor = _tikz_math_size_floor()

    plot_data = np.load(results_dir / "milestone1_plot_data.npz")
    x_prof = plot_data["vprof_x"]
    v_exact = plot_data["vprof_v_exact"][3]
    v_pred = plot_data["vprof_v_pred"][3]
    eps_ref = float(plot_data["conv_xi"][2])
    pf_exact = np.exp(-np.clip(v_exact, 0.0, 40.0) / max(eps_ref, 1e-6))

    dv_all = np.abs(np.gradient(v_exact, x_prof))
    dp_all = np.abs(np.gradient(pf_exact, x_prof))

    # Subsample B1 profile while preserving exact probe x=-0.68 and wall x=0.0
    mask_a = (x_prof >= -1.52) & (x_prof <= 0.0)
    idx_cand = np.where(mask_a)[0]
    pick_idx = sorted(
        set(idx_cand[::3].tolist())
        | {int(idx_cand[0]), int(idx_cand[-1]), int(np.argmin(np.abs(x_prof - (-0.68))))}
    )

    def _coords(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(xs, ys))

    x_sub = x_prof[pick_idx]
    coords_vp = _coords(x_sub, v_pred[pick_idx])
    coords_ve = _coords(x_sub, v_exact[pick_idx])
    coords_pf = _coords(x_sub, pf_exact[pick_idx])
    coords_dv = _coords(x_sub, np.clip(dv_all[pick_idx], 1e-6, 15.0))
    coords_dp = _coords(x_sub, np.clip(dp_all[pick_idx], 1e-6, 15.0))

    # Closed basin gradient-gap ribbon on [-1.20, -0.60] matching Figure 4(a-right)
    dv_clip = np.clip(dv_all, 1e-6, 15.0)
    dp_clip = np.clip(dp_all, 1e-6, 15.0)
    x_rib = np.concatenate(([-1.20], x_sub[(x_sub > -1.20) & (x_sub < -0.60)], [-0.60]))
    dv_rib = np.interp(x_rib, x_prof, dv_clip)
    dp_rib = np.interp(x_rib, x_prof, dp_clip)
    coords_grad_ribbon = " ".join(
        [f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(x_rib, dv_rib)]
        + [f"({float(xv):.4f},{float(yv):.6g})" for xv, yv in zip(x_rib[::-1], dp_rib[::-1])]
    )

    idx_probe = int(np.argmin(np.abs(x_prof - (-0.68))))
    vp_probe = float(v_pred[idx_probe])
    pf_probe_scaled = float(pf_exact[idx_probe]) * (0.60 / 1.05)
    slope_v = float((v_pred[idx_probe + 2] - v_pred[idx_probe - 2]) / max(float(x_prof[idx_probe + 2] - x_prof[idx_probe - 2]), 1e-6))
    dx_t = 0.16
    dy_t = abs(slope_v) * dx_t

    idx_cal = int(np.argmin(np.abs(x_prof - (-0.85))))
    dv_cal = float(dv_all[idx_cal])
    dp_cal = float(dp_all[idx_cal])

    idx_l1 = int(np.argmin(np.abs(x_prof - (-1.18))))
    dv_lbl_y = float(dv_all[idx_l1]) * 1.95
    idx_l2 = int(np.argmin(np.abs(x_prof - (-0.42))))
    dp_lbl_y = max(float(dp_all[idx_l2]) * 0.24, 3e-5)

    def _fmt_sci_tex(val: float) -> str:
        exp = int(np.floor(np.log10(val)))
        mant = val / (10.0 ** exp)
        if mant >= 9.95:
            exp += 1
            mant = 1.0
        return f"${mant:.1f}{{\\times}}10^{{{exp}}}$"

    def _fmt_lre_tex(val: float) -> str:
        return f"${val:.3f}$"

    names = list(tail_data.keys())
    y_vals_b = [4.0, 3.0, 2.0, 1.0]

    # Paradigm-grouped Mode A encoding: 4 cleanly separated tracks per benchmark row
    # (zero 44-point vertical smearing across rows).
    linear_keys = ("vanilla", "piratenet")
    softbc_keys = ("donis", "mv", "ce_hjb", "score", "piratenet_hjb", "hjb_donis")
    hardbc_keys = ("deepokan", "piratenet_hjb_hardbc", "score_hardbc")

    b_extras_list: list[str] = []
    lin_pts_tex: list[str] = []
    soft_best_tex: list[str] = []
    hard_best_rows: list[str] = []
    ld_rows_tex: list[str] = []
    ld_lbls_tex: list[str] = []

    for idx_b, bname in enumerate(names):
        yy = y_vals_b[idx_b]

        # Track 1 (+0.30): Linear BKE (P_f, 2 ops) [min, max]
        y_lin = yy + 0.30
        lin_vals = [float(tail_data[bname][k][0]) for k in linear_keys]
        lin_lo, lin_hi = min(lin_vals), max(lin_vals)
        b_extras_list.append(
            f"\\addplot[mgrey,line width=1.15pt] coordinates {{({lin_lo:.6g},{y_lin:.2f})({lin_hi:.6g},{y_lin:.2f})}};"
        )
        lin_pts_tex.append(f"({lin_lo:.6g},{y_lin:.2f}) ({lin_hi:.6g},{y_lin:.2f})")

        # Track 2 (+0.10): Soft-BC / DONIS (6 ops) best marker + full [best, worst] span
        y_soft = yy + 0.10
        soft_vals = [float(tail_data[bname][k][0]) for k in softbc_keys]
        soft_lo, soft_hi = min(soft_vals), max(soft_vals)
        b_extras_list.append(
            f"\\addplot[morange!60,line width=1.00pt] coordinates {{({soft_lo:.6g},{y_soft:.2f})({soft_hi:.6g},{y_soft:.2f})}};\n"
            f"\\addplot[morange!75,line width=0.60pt] coordinates {{({soft_hi:.6g},{y_soft - 0.06:.2f})({soft_hi:.6g},{y_soft + 0.06:.2f})}};"
        )
        soft_best_tex.append(f"({soft_lo:.6g},{y_soft:.2f})")

        # Track 3 (-0.10): Hard-BC baselines (3 ops) best marker (±SD) + [best, worst] span
        y_hard = yy - 0.10
        hard_pairs = [tail_data[bname][k] for k in hardbc_keys]
        hard_best_m, hard_best_sd = min(hard_pairs, key=lambda t: float(t[0]))
        hard_best_m, hard_best_sd = float(hard_best_m), float(hard_best_sd)
        hard_hi = max(float(t[0]) for t in hard_pairs)
        ep_h = min(hard_best_sd, 17.5 - hard_best_m)
        em_h = min(hard_best_sd, hard_best_m * 0.60)
        b_extras_list.append(
            f"\\addplot[mblue!65,line width=1.00pt] coordinates {{({hard_best_m:.6g},{y_hard:.2f})({hard_hi:.6g},{y_hard:.2f})}};\n"
            f"\\addplot[mblue!80,line width=0.60pt] coordinates {{({hard_hi:.6g},{y_hard - 0.06:.2f})({hard_hi:.6g},{y_hard + 0.06:.2f})}};"
        )
        hard_best_rows.append(f"{hard_best_m:.6g} {y_hard:.2f} {ep_h:.6g} {em_h:.6g}\\\\")

        # Track 4 (-0.30): LD-PI-DeepONet (Ours, 3-seed mean ± SD) + direct value readout
        y_ld = yy - 0.30
        l_m, l_sd = tail_data[bname]["ld"]
        l_m, l_sd = float(l_m), float(l_sd)
        em_l = min(l_sd, l_m * 0.60)
        ep_l = l_sd
        ld_rows_tex.append(f"{l_m:.6g} {y_ld:.2f} {ep_l:.6g} {em_l:.6g}\\\\")
        x_lbl = max(0.0040, (l_m - em_l) * 0.78)
        ld_lbls_tex.append(
            f"\\node[anchor=east,font=\\fontsize{{6.0}}{{7.2}}\\selectfont,fill=white,fill opacity=0.82,text opacity=1.0,inner sep=0.6pt] "
            f"at (axis cs:{x_lbl:.6g},{y_ld:.2f}) {{{_fmt_lre_tex(l_m)}}};"
        )

    b_extras_str = "\n".join(b_extras_list)
    lin_coords_str = " ".join(lin_pts_tex)
    soft_coords_str = " ".join(soft_best_tex)
    hard_tbl_str = "\n".join(hard_best_rows)
    ld_tbl_str = "\n".join(ld_rows_tex)
    ld_lbls_str = "\n".join(ld_lbls_tex)

    # Mode B: crisp progression stems CMC(1) -> SuS(median) -> LD+IS(3-seed mean + [min, max] bracket) + ESS (%) bars
    c_plots_tex: list[str] = []
    sus_rows_tex: list[str] = []
    ldis_rows_tex: list[str] = []
    c_lbls_tex: list[str] = []
    ess_bars_tex: list[str] = []

    for idx_b, bname in enumerate(names):
        yy = y_vals_b[idx_b]
        cd = is_cert[bname]
        v_mean = float(cd["vrf_mean"])
        v_seeds = [float(v) for v in cd["vrf_seeds"]]
        v_lo, v_hi = min(v_seeds), max(v_seeds)
        ess_m = float(cd["ess_mean"])
        sus_v = float(cd["sus_vrf_med"])

        c_plots_tex.append(
            f"\\addplot[mgrey!85,line width=0.95pt] coordinates {{(1,{yy:.1f})({sus_v:.6g},{yy:.1f})}};\n"
            f"\\addplot[mteal,line width=1.35pt] coordinates {{({sus_v:.6g},{yy:.1f})({v_mean:.6g},{yy:.1f})}};\n"
            f"\\addplot[mteal!75!black,line width=0.80pt] coordinates {{({v_lo:.6g},{yy:.1f})({v_hi:.6g},{yy:.1f})}};\n"
            f"\\addplot[mteal!75!black,line width=0.55pt] coordinates {{({v_lo:.6g},{yy - 0.055:.3f})({v_lo:.6g},{yy + 0.055:.3f})}};\n"
            f"\\addplot[mteal!75!black,line width=0.55pt] coordinates {{({v_hi:.6g},{yy - 0.055:.3f})({v_hi:.6g},{yy + 0.055:.3f})}};\n"
            f"\\addplot[only marks,mark=*,mark size=1.45pt,mark options={{fill=white,draw=black,line width=0.55pt}}] coordinates {{(1,{yy:.1f})}};"
        )
        sus_rows_tex.append(f"({sus_v:.6g},{yy:.1f})")
        ldis_rows_tex.append(f"({v_mean:.6g},{yy:.1f})")
        c_lbls_tex.append(
            f"\\node[anchor=south,font=\\fontsize{{5.9}}{{7.0}}\\selectfont,inner sep=0.8pt] "
            f"at (axis cs:{sus_v:.6g},{yy + 0.16:.2f}) {{${int(round(sus_v))}$}};\n"
            f"\\node[anchor=west,font=\\fontsize{{6.1}}{{7.2}}\\selectfont,inner sep=0.8pt] "
            f"at ([xshift=3.0pt]axis cs:{v_hi:.6g},{yy:.1f}) {{{_fmt_sci_tex(v_mean)}}};"
        )

        # Match exact axis vertical mapping: at y=3.26cm, height=3.14cm, ymin=0.35, ymax=4.65
        y_cm = 3.26 + ((yy - 0.35) / 4.30) * 3.14
        bar_x0, bar_w, bar_h = 14.08, 1.44, 0.22
        fill_w = bar_w * np.clip(ess_m / 100.0, 0.0, 1.0)
        y_bot = 3.26 + (((0.35 if idx_b == 3 else yy - 0.50) - 0.35) / 4.30) * 3.14
        y_top = 3.26 + (((4.65 if idx_b == 0 else yy + 0.50) - 0.35) / 4.30) * 3.14
        band_fill = f"\\fill[black!3] (14.08,{y_bot:.3f}) rectangle (16.44,{y_top:.3f});\n" if idx_b in (0, 2) else ""
        ess_bars_tex.append(
            f"{band_fill}"
            f"\\fill[mteal!82,draw=mteal!90!black,line width=0.35pt] ({bar_x0:.3f},{y_cm - 0.5 * bar_h:.3f}) rectangle ({bar_x0 + fill_w:.3f},{y_cm + 0.5 * bar_h:.3f});\n"
            f"\\node[anchor=west,font=\\fontsize{{6.3}}{{7.5}}\\selectfont,inner sep=1.0pt] at ({bar_x0 + bar_w + 0.08:.3f},{y_cm:.3f}) {{${ess_m:.1f}\\%$}};"
        )

    c_all_tex = "\n".join(c_plots_tex)
    c_lbls_str = "\n".join(c_lbls_tex)
    ess_all_tex = "\n".join(ess_bars_tex)

    # Panel-specific 2x2 dedicated bottom legends (zero Mode A / Mode B symbol confusion)
    leg_tex_str = "\n".join([
        # Mode A Legend (left half: x = 0.20 .. 8.05)
        r"\draw[mgrey,line width=1.15pt] (0.28,1.24)--(0.76,1.24);",
        r"\draw[fill=mgrey!80,draw=black!75,line width=0.45pt] (0.32,1.24) circle[radius=1.30pt] (0.72,1.24) circle[radius=1.30pt];",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (0.88,1.24) {Linear BKE ($2$ ops, min--max)};",

        r"\draw[morange!60,line width=1.00pt] (4.24,1.24)--(4.72,1.24);",
        r"\draw[morange!75,line width=0.60pt] (4.72,1.18)--(4.72,1.30);",
        r"\node[inner sep=0pt] at (4.30,1.24) {\tikz\draw[morange,only marks,mark=square*,mark size=1.45pt,mark options={solid,fill=morange,draw=white,line width=0.35pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (4.84,1.24) {Soft-BC / DONIS ($6$, best \& span)};",

        r"\draw[mblue!65,line width=1.00pt] (0.28,0.68)--(0.76,0.68);",
        r"\draw[mblue!80,line width=0.60pt] (0.76,0.62)--(0.76,0.74);",
        r"\node[inner sep=0pt] at (0.34,0.68) {\tikz\draw[mblue,only marks,mark=triangle*,mark size=1.65pt,mark options={solid,fill=white,draw=mblue!95!black,line width=0.70pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (0.88,0.68) {Hard-BC baselines ($3$, best \& span)};",

        r"\draw[mteal!80!black,line width=0.80pt] (4.24,0.68)--(4.72,0.68);",
        r"\draw[mteal!80!black,line width=0.60pt] (4.24,0.62)--(4.24,0.74) (4.72,0.62)--(4.72,0.74);",
        r"\node[inner sep=0pt] at (4.48,0.68) {\tikz\draw[mteal,only marks,mark=star,mark size=2.30pt,mark options={solid,fill=mteal,draw=mteal!65!black,line width=0.45pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (4.84,0.68) {\textbf{LD-PI-DeepONet} (mean $\pm$ SD)};",

        # Mode B + ESS Legend (right half: x = 8.40 .. 16.39)
        r"\node[inner sep=0pt] at (8.62,1.24) {\tikz\draw[only marks,mark=*,mark size=1.45pt,mark options={fill=white,draw=black,line width=0.55pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (8.82,1.24) {CMC ($1{\times}$ reference)};",

        r"\node[inner sep=0pt] at (12.30,1.24) {\tikz\draw[only marks,mark=diamond*,mark size=1.80pt,mark options={fill=morange,draw=white,line width=0.35pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (12.50,1.24) {SuS (median VRF)};",

        r"\draw[mteal!80!black,line width=0.80pt] (8.44,0.68)--(8.84,0.68);",
        r"\draw[mteal!80!black,line width=0.60pt] (8.44,0.62)--(8.44,0.74) (8.84,0.62)--(8.84,0.74);",
        r"\node[inner sep=0pt] at (8.64,0.68) {\tikz\draw[mteal,only marks,mark=star,mark size=2.30pt,mark options={solid,fill=mteal,draw=mteal!65!black,line width=0.45pt}] plot coordinates {(0,0)};};",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (8.94,0.68) {\textbf{LD+IS} (3-seed mean, range)};",

        r"\fill[mteal!82,draw=mteal!90!black,line width=0.35pt] (12.16,0.59) rectangle (12.50,0.77);",
        r"\node[anchor=west,font=\fontsize{6.4}{7.6}\selectfont,inner sep=1pt] at (12.60,0.68) {\textbf{ESS} (effective sample size)};",
    ])

    tex_src = rf"""\documentclass{{article}}
\usepackage[paperwidth=16.51cm,paperheight=13.65cm,margin=0pt]{{geometry}}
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
\definecolor{{mamber}}{{HTML}}{{444444}}
\definecolor{{mgrid}}{{HTML}}{{E8EAEC}}

\tikzset{{
  every picture/.style={{font=\fontsize{{8.2}}{{10}}\selectfont,>=Latex}},
  every node/.style={{font=\fontsize{{8.2}}{{10}}\selectfont,inner sep=1.5pt}},
  head/.style={{font=\fontsize{{9.0}}{{11}}\selectfont\bfseries,anchor=west}},
  tinytext/.style={{font=\fontsize{{7.1}}{{8.6}}\selectfont}},
  eq/.style={{font=\fontsize{{7.4}}{{9.0}}\selectfont,align=center}},
  wire/.style={{draw=black,line width=.50pt}},
  arr/.style={{->,black,line width=.65pt}},
}}
\pgfplotsset{{
  mresult/.style={{
    scale only axis,anchor=south west,axis lines*=left,
    axis line style={{black,line width=.55pt}},
    tick align=outside,tick style={{black,line width=.50pt}},
    major tick length=2.3pt,minor tick num=0,scaled ticks=false,
    tick label style={{font=\fontsize{{7.2}}{{8.6}}\selectfont}},
    label style={{font=\fontsize{{7.8}}{{9.2}}\selectfont}},
    ymajorgrids=true,xmajorgrids=false,
    grid style={{mgrid,line width=.35pt}},
    unbounded coords=jump,clip=true,
  }}
}}

\begin{{document}}
\noindent\begin{{tikzpicture}}[x=1cm,y=1cm]
\begin{{pgfinterruptboundingbox}}

% ==================== TOP ROW (a) ====================
\node[head] at (0.12,13.26) {{(a) Cole--Hopf log-potential lift, gradient rescue, and dual-space geometry}};

% --- a1: Real B1 dual profile (V left, Pf right, purely symbolic ticks) ---
\node[tinytext,anchor=south west,inner sep=1pt] at (0.85,12.28) {{$V(x,T)$}};
\node[tinytext,anchor=south east,inner sep=1pt] at (4.70,12.28) {{$P_f(x,T)$}};
\begin{{axis}}[mresult,at={{(0.85cm,9.18cm)}},width=3.85cm,height=3.04cm,
  xmin=-1.52,xmax=0.04,xtick={{-1.0,0}},xticklabels={{well,$\partial D$}},
  ymin=0,ymax=0.60,ytick=\empty,
  xlabel={{State $x \in D$}},
  xlabel style={{at={{(axis description cs:.5,-.15)}},anchor=north}},
  clip=true]
\draw[mgrey,densely dotted,line width=0.48pt] (axis cs:-0.60,0)--(axis cs:-0.60,0.60);
\draw[black!75,line width=0.55pt] (axis cs:0.0,0)--(axis cs:0.0,0.60);

\addplot[mteal,line width=1.18pt] coordinates {{{coords_vp}}};
\addplot[black,densely dotted,line width=0.95pt] coordinates {{{coords_ve}}};

% Vertical CH lift arrow + tangent triangle above V at basin probe (clear of left inline key)
\draw[arr,mamber,densely dashed,line width=0.65pt] (axis cs:-0.68,{pf_probe_scaled + 0.014:.5f})--(axis cs:-0.68,{vp_probe - 0.015:.5f});
\node[font=\fontsize{{5.8}}{{6.8}}\selectfont,fill=white,fill opacity=0.90,text opacity=1.0,anchor=west,inner sep=0.6pt] at (axis cs:-0.63,{0.5*(pf_probe_scaled + vp_probe):.5f}) {{$-\varepsilon\log$}};
\draw[black!60,line width=0.45pt] (axis cs:-0.68,{vp_probe:.5f}) -- (axis cs:{-0.68 + dx_t:.4f},{vp_probe:.5f}) -- (axis cs:{-0.68 + dx_t:.4f},{vp_probe - dy_t:.5f}) -- cycle;
\draw[fill=white,draw=mteal,line width=0.65pt] (axis cs:-0.68,{vp_probe:.5f}) circle[radius=1.5pt];
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:-0.68,{pf_probe_scaled:.5f}) circle[radius=1.4pt];

% Exact BC node at dD & flat P_f callout (zero digits)
\draw[fill=mamber,draw=mteal!70!black,line width=0.55pt] (axis cs:0,0) circle[radius=1.5pt];
\draw[arr,mteal!70!black,line width=0.5pt] (axis cs:-0.28,0.07)--(axis cs:-0.03,0.01);
\node[tinytext,fill=white,fill opacity=0.92,text opacity=1.0,anchor=east,inner sep=1pt] at (axis cs:-0.26,0.08) {{exact BC}};
\draw[arr,morange,line width=0.5pt] (axis cs:-1.05,0.12)--(axis cs:-1.05,0.016);
\node[tinytext,anchor=south,inner sep=1pt] at (axis cs:-1.06,0.125) {{$P_f \ll \varepsilon$}};

% Compact borderless inline key inside open left basin
\draw[mteal,line width=1.15pt] (axis cs:-1.46,0.38)--(axis cs:-1.30,0.38);
\node[tinytext,anchor=west,inner sep=1pt] at (axis cs:-1.27,0.38) {{$\hat{{V}}_\Phi$}};
\draw[black,densely dotted,line width=0.95pt] (axis cs:-1.46,0.31)--(axis cs:-1.30,0.31);
\node[tinytext,anchor=west,inner sep=1pt] at (axis cs:-1.27,0.31) {{Exact $V$}};
\draw[morange,dashed,line width=1.0pt] (axis cs:-1.46,0.24)--(axis cs:-1.30,0.24);
\node[tinytext,anchor=west,inner sep=1pt] at (axis cs:-1.27,0.24) {{$P_f=e^{{-V/\varepsilon}}$}};
\end{{axis}}

\begin{{axis}}[mresult,at={{(0.85cm,9.18cm)}},width=3.85cm,height=3.04cm,
  axis y line*=right,axis x line=none,
  axis line style={{black,line width=.55pt}},
  tick style={{black,line width=.50pt}},
  xmin=-1.52,xmax=0.04,ymin=0,ymax=1.05,ytick=\empty,
  ymajorgrids=false,xmajorgrids=false,clip=false]
\addplot[morange,dashed,line width=1.05pt] coordinates {{{coords_pf}}};
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:0,1) circle[radius=1.4pt];
\end{{axis}}
\node[eq] at (2.78,7.80) {{$V(x,T)=-\varepsilon\log P_f(x,T),\quad \varepsilon \ll 1$}};

% Operator a1 -> a2
\draw[arr,mteal,line width=0.75pt] (5.12,10.70)--node[above,tinytext,black]{{$\partial_x$}}(5.62,10.70);

% --- a2: Real Semi-Log Spatial Gradient Rescue (symbolic) ---
\node[tinytext,anchor=south west,inner sep=1pt] at (6.20,12.28) {{$|\partial_x(\cdot)|$}};
\begin{{axis}}[mresult,at={{(6.20cm,9.18cm)}},width=3.80cm,height=3.04cm,
  xmin=-1.52,xmax=0.04,xtick={{-1.0,0}},xticklabels={{well,$\partial D$}},
  ymode=log,ymin=1e-6,ymax=32,ytick=\empty,
  xlabel={{State $x \in D$}},
  xlabel style={{at={{(axis description cs:.5,-.15)}},anchor=north}},
  clip=true]
\draw[black!45,dotted,line width=0.48pt] (axis cs:-1.20,1e-6)--(axis cs:-1.20,32) (axis cs:-0.60,1e-6)--(axis cs:-0.60,32);
\draw[black!75,line width=0.55pt] (axis cs:0.0,1e-6)--(axis cs:0.0,32);

\addplot[mteal,line width=1.15pt] coordinates {{{coords_dv}}};
\addplot[morange,dashed,line width=1.05pt] coordinates {{{coords_dp}}};

\draw[wire,black,line width=0.52pt] (axis cs:-0.89,{dp_cal:.6g})--(axis cs:-0.81,{dp_cal:.6g}) (axis cs:-0.89,{dv_cal:.6g})--(axis cs:-0.81,{dv_cal:.6g});
\draw[<->,black,line width=0.65pt] (axis cs:-0.85,{dp_cal * 1.15:.6g})--(axis cs:-0.85,{dv_cal * 0.87:.6g});
\draw[fill=white,draw=mteal,line width=0.65pt] (axis cs:-0.85,{dv_cal:.6g}) circle[radius=1.45pt];
\draw[fill=white,draw=morange,line width=0.65pt] (axis cs:-0.85,{dp_cal:.6g}) circle[radius=1.45pt];
\draw[mamber,line width=0.55pt] (axis cs:-0.85,{dv_cal * 1.25:.6g})--(axis cs:-0.70,4.2)--(axis cs:-0.26,4.2);
\node[tinytext,anchor=south,fill=white,fill opacity=0.95,text opacity=1.0,inner sep=1.1pt] at (axis cs:-0.50,4.6) {{$\varepsilon e^{{V/\varepsilon}}$ rescue}};

\node[tinytext,anchor=south,inner sep=1pt] at (axis cs:-1.18,{dv_lbl_y:.6g}) {{$|\partial_x V|$}};
\node[tinytext,anchor=north west,inner sep=1pt] at (axis cs:-0.44,{dp_lbl_y:.6g}) {{$|\partial_x P_f|$}};
\end{{axis}}
\node[eq] at (8.10,7.80) {{$|\partial_x V|/|\partial_x P_f|=\varepsilon/P_f=\varepsilon e^{{V/\varepsilon}}$}};

% Operator a2 -> a3
\draw[arr,mamber,line width=0.75pt] (10.22,10.70)--node[above,tinytext,black]{{$-D_\Sigma\nabla_x$}}(10.74,10.70);

% --- a3: Native TikZ Isometric Dual Quotient Planes (zero digits) ---
\begin{{scope}}[shift={{(10.92,8.46)}}]
  \fill[white,draw=black!65,line width=0.60pt] (0.15,0.85)--(3.55,0.40)--(4.85,1.38)--(1.45,1.83)--cycle;
  \draw[black!16,line width=0.30pt] (1.00,0.74)--(2.30,1.72) (1.85,0.63)--(3.15,1.61) (2.70,0.51)--(4.00,1.49);
  \draw[black!16,line width=0.30pt] (0.58,1.18)--(3.98,0.73) (1.02,1.50)--(4.42,1.05);
  \draw[morange,densely dashed,line width=0.92pt] (3.55,0.40)--(4.85,1.38);

  \fill[white,draw=mteal,line width=0.70pt] (0.15,3.15)--(3.55,2.70)--(4.85,3.68)--(1.45,4.13)--cycle;
  \draw[black!16,line width=0.30pt] (1.00,3.04)--(2.30,4.02) (1.85,2.93)--(3.15,3.91) (2.70,2.81)--(4.00,3.79);
  \draw[black!16,line width=0.30pt] (0.58,3.48)--(3.98,3.03) (1.02,3.80)--(4.42,3.35);
  \draw[mteal,densely dashed,line width=0.95pt] (3.55,2.70)--(4.85,3.68);

  \draw[mamber,dotted,line width=0.55pt] (1.25,1.35)--(1.25,3.65);
  \draw[mamber,dotted,line width=0.55pt] (2.95,1.22)--(2.95,3.52);
  \draw[arr,mamber,densely dashed,line width=0.68pt] (1.82,1.10)--(1.82,3.30);
  \node[tinytext,fill=white,fill opacity=0.92,text opacity=1.0,anchor=east,inner sep=1.0pt] at (1.68,2.26) {{$-\varepsilon\log$}};

  \draw[fill=white,draw=morange,line width=0.65pt] (1.82,1.10) circle[radius=1.5pt];
  \draw[fill=morange] (1.25,1.35) circle[radius=1.0pt] (2.95,1.22) circle[radius=1.0pt];
  \draw[arr,morange!85!black,line width=0.65pt] (1.82,1.10)--(2.38,1.03);
  \node[tinytext,fill=white,fill opacity=0.88,text opacity=1,inner sep=0.9pt,anchor=north] at (2.54,0.88) {{$\nabla_x P_f$ vanishes}};
  \node[tinytext,anchor=west,inner sep=1pt] at (4.35,0.68) {{$\partial D$}};
  \node[tinytext,anchor=north west,inner sep=1pt] at (0.20,0.48) {{Linear manifold $P_f$}};

  \draw[fill=white,draw=mteal,line width=0.70pt] (1.82,3.40) circle[radius=1.55pt];
  \draw[fill=mteal] (1.25,3.65) circle[radius=1.05pt] (2.95,3.52) circle[radius=1.05pt];
  \draw[arr,mblue,line width=0.78pt] (1.82,3.40)--(3.72,3.02);
  \draw[arr,mteal!85!black,line width=0.92pt] (1.82,3.40)--(4.18,3.48);
  \draw[mamber,dotted,line width=0.50pt] (3.72,3.02)--(4.18,3.48);
  \draw[fill=white,draw=mblue,line width=0.65pt] (4.24,3.48) circle[radius=1.4pt];

  \node[tinytext,anchor=east,inner sep=1pt] at (1.66,3.40) {{$x$}};
  \node[tinytext,anchor=south,inner sep=1pt] at (3.45,4.16) {{$\tilde{{f}}=f-D_\Sigma\nabla_x V$}};
  \node[tinytext,fill=white,fill opacity=0.88,text opacity=1.0,anchor=north,inner sep=0.8pt] at (3.18,2.58) {{$-\nabla_x V$}};
  \node[tinytext,fill=white,fill opacity=0.85,text opacity=1,inner sep=0.8pt,anchor=west] at (4.36,3.20) {{exact BC}};
  \node[tinytext,anchor=south west,inner sep=1pt] at (0.20,4.22) {{Action manifold $V$}};
\end{{scope}}
\node[eq] at (13.65,7.80) {{$\tilde{{f}}=f-D_\Sigma\nabla_x V,\quad\|\nabla_x P_f\|\ll\|\nabla_x V\|$}};

% ==================== BOTTOM ROW (b) & (c) ====================
\node[head] at (0.12,7.10) {{(b) Mode A: Tail accuracy across operator families}};
\node[head] at (8.40,7.10) {{(c) Mode B: Unbiased IS speedup (VRF) \& ESS}};

% --- Panel (b): Mode A ---
\begin{{axis}}[mresult,at={{(2.94cm,3.26cm)}},width=5.12cm,height=3.14cm,
  xmode=log,log basis x=10,xmin=0.0028,xmax=18.0,xtick={{0.01,0.1,1,10}},xticklabels={{$10^{{-2}}$,$10^{{-1}}$,$10^0$,$10^1$}},
  ymin=0.35,ymax=4.65,ytick={{1,2,3,4}},
  yticklabels={{\textbf{{B4}}\;Two-sided slab (8D),\textbf{{B3}}\;Crack-load RUL (2D),\textbf{{B2}}\;Hypoelliptic (2D),\textbf{{B1}}\;Double-well (1D)}},
  xmajorgrids=false,ymajorgrids=false,
  xlabel={{Mode A: Rare-tail $\mathrm{{LRE}}$ ($\downarrow$ better)}},
  xlabel style={{at={{(axis description cs:.5,-.16)}},anchor=north}},
  clip=false]
\fill[black!3] (axis cs:0.0028,3.5)--(axis cs:18.0,3.5)--(axis cs:18.0,4.65)--(axis cs:0.0028,4.65)--cycle;
\fill[black!3] (axis cs:0.0028,1.5)--(axis cs:18.0,1.5)--(axis cs:18.0,2.5)--(axis cs:0.0028,2.5)--cycle;
\fill[mteal!5] (axis cs:0.0028,0.35)--(axis cs:0.10,0.35)--(axis cs:0.10,4.65)--(axis cs:0.0028,4.65)--cycle;
\fill[morange!4] (axis cs:1.0,0.35)--(axis cs:18.0,0.35)--(axis cs:18.0,4.65)--(axis cs:1.0,4.65)--cycle;

\draw[black!55,densely dashed,line width=0.60pt] (axis cs:0.10,0.35)--(axis cs:0.10,4.65);
\draw[black!45,dotted,line width=0.55pt] (axis cs:1.0,0.35)--(axis cs:1.0,4.65);
\node[tinytext,anchor=south,inner sep=1pt] at (axis cs:0.017,4.68) {{accurate ($<0.1$)}};
\node[tinytext,anchor=south,inner sep=1pt] at (axis cs:4.2,4.68) {{tail collapse ($\ge 1$)}};

\draw[black!16,line width=0.35pt] (axis cs:0.0028,1.5)--(axis cs:18.0,1.5);
\draw[black!16,line width=0.35pt] (axis cs:0.0028,2.5)--(axis cs:18.0,2.5);
\draw[black!16,line width=0.35pt] (axis cs:0.0028,3.5)--(axis cs:18.0,3.5);

{b_extras_str}

\addplot[only marks,mark=*,mark size=1.35pt,mark options={{solid,fill=mgrey!80,draw=black!75,line width=0.45pt}}] coordinates {{{lin_coords_str}}};
\addplot[only marks,mark=square*,mark size=1.50pt,mark options={{solid,fill=morange,draw=white,line width=0.35pt}}] coordinates {{{soft_coords_str}}};
\addplot[mblue,only marks,mark=triangle*,mark size=1.70pt,mark options={{solid,fill=white,draw=mblue!95!black,line width=0.70pt}},
  error bars/.cd,x dir=both,x explicit,
  error bar style={{color=mblue!95!black,line width=0.55pt}},
  error mark options={{rotate=90,mark size=1.2pt,line width=0.50pt}}]
table[row sep=crcr,x=x,y=y,x error plus=ep,x error minus=em] {{
x y ep em\\
{hard_tbl_str}
}};

\addplot[mteal,only marks,mark=star,mark size=2.65pt,mark options={{solid,fill=mteal,draw=mteal!65!black,line width=0.45pt}},line width=0.80pt,
  error bars/.cd,x dir=both,x explicit,
  error bar style={{color=mteal!75!black,line width=0.80pt}},
  error mark options={{rotate=90,mark size=1.5pt,line width=0.65pt}}]
table[row sep=crcr,x=x,y=y,x error plus=ep,x error minus=em] {{
x y ep em\\
{ld_tbl_str}
}};
{ld_lbls_str}
\end{{axis}}
\node[eq] at (5.50,2.04) {{$\mathrm{{LRE}}=\mathbb{{E}}[|\log_{{10}}(\hat{{P}}_f/P_f)|]$}};

% --- Panel (c): Mode B ---
\begin{{axis}}[mresult,at={{(8.42cm,3.26cm)}},width=5.32cm,height=3.14cm,
  xmode=log,log basis x=10,xmin=0.50,xmax=1.8e9,xtick={{1,1e2,1e4,1e6,1e8}},xticklabels={{$10^0$,$10^2$,$10^4$,$10^6$,$10^8$}},
  ymin=0.35,ymax=4.65,ytick={{1,2,3,4}},yticklabels={{}},
  xmajorgrids=false,ymajorgrids=false,
  xlabel={{Mode B: Variance reduction $\mathrm{{VRF}}$ vs.\ CMC ($\uparrow$)}},
  xlabel style={{at={{(axis description cs:.5,-.16)}},anchor=north}},
  clip=false]
\fill[black!3] (axis cs:0.50,3.5)--(axis cs:1.8e9,3.5)--(axis cs:1.8e9,4.65)--(axis cs:0.50,4.65)--cycle;
\fill[black!3] (axis cs:0.50,1.5)--(axis cs:1.8e9,1.5)--(axis cs:1.8e9,2.5)--(axis cs:0.50,2.5)--cycle;
\draw[black!16,line width=0.35pt] (axis cs:0.50,1.5)--(axis cs:1.8e9,1.5);
\draw[black!16,line width=0.35pt] (axis cs:0.50,2.5)--(axis cs:1.8e9,2.5);
\draw[black!16,line width=0.35pt] (axis cs:0.50,3.5)--(axis cs:1.8e9,3.5);

\draw[black,dotted,line width=0.75pt] (axis cs:1,0.35)--(axis cs:1,4.65);
\node[tinytext,anchor=south west,inner sep=1pt] at (axis cs:1.25,4.68) {{CMC ($1\times$)}};

{c_all_tex}

\addplot[only marks,mark=diamond*,mark size=1.85pt,mark options={{fill=morange,draw=white,line width=0.35pt}}] coordinates {{{" ".join(sus_rows_tex)}}};
\addplot[only marks,mark=star,mark size=2.65pt,mark options={{solid,fill=mteal,draw=mteal!65!black,line width=0.45pt}}] coordinates {{{" ".join(ldis_rows_tex)}}};
{c_lbls_str}
\end{{axis}}
\node[eq] at (11.55,2.04) {{$\mathrm{{VRF}}=\mathrm{{Var}}_{{\mathrm{{CMC}}}}/\mathrm{{Var}}_{{\tilde{{\mathbb{{P}}}}}},\quad\mathrm{{ESS}}=(\sum w_i)^2/(N\sum w_i^2)$}};

% --- ESS (%) Column ---
\node[tinytext,anchor=south,inner sep=1pt] at (14.80,6.44) {{\textbf{{ESS (\%)}}}};
{ess_all_tex}
\draw[black!16,line width=0.35pt] (14.08,4.100)--(16.44,4.100) (14.08,4.830)--(16.44,4.830) (14.08,5.560)--(16.44,5.560);
\draw[wire,mgrey!80,line width=0.45pt] (14.08,3.26)--(14.08,6.40);
\draw[black!22,densely dotted,line width=0.40pt] (14.80,3.26)--(14.80,6.40);
\draw[black!35,line width=0.45pt] (15.52,3.26)--(15.52,6.40);
\draw[wire,black!55,line width=0.45pt] (14.08,3.26)--(15.52,3.26) (14.08,3.26)--(14.08,3.19) (14.80,3.26)--(14.80,3.19) (15.52,3.26)--(15.52,3.19);
\node[font=\fontsize{{6.4}}{{7.6}}\selectfont,anchor=north,inner sep=1pt] at (14.08,3.16) {{$0$}};
\node[font=\fontsize{{6.4}}{{7.6}}\selectfont,anchor=north,inner sep=1pt] at (14.80,3.16) {{$50$}};
\node[font=\fontsize{{6.4}}{{7.6}}\selectfont,anchor=north,inner sep=1pt] at (15.52,3.16) {{$100$}};

% ==================== DEDICATED PANEL LEGENDS ====================
\draw[black!22,line width=0.45pt] (0.12,1.64)--(16.39,1.64);
\draw[black!22,line width=0.40pt] (8.18,0.42)--(8.18,1.54);
{leg_tex_str}

% Bottom footer removed (caption owned by LaTeX)

\end{{pgfinterruptboundingbox}}
\useasboundingbox (0,0) rectangle (16.51,13.65);
\end{{tikzpicture}}
\end{{document}}
"""

    tex_dir = results_dir / "tex_preview"
    tex_dir.mkdir(parents=True, exist_ok=True)
    tex_path = tex_dir / "fig2_empirical_overview.tex"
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

    compiled_pdf = tex_dir / "fig2_empirical_overview.pdf"
    pdf_path = out_dir / "fig2_empirical_overview.pdf"
    png_path = out_dir / "fig2_empirical_overview.png"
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

    print(f"Saved Digit-Free Figure 2: {pdf_path} and {png_path}")


def main() -> None:
    results_dir = ROOT_DIR / "results"
    out_dir = results_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    tail_data, is_cert, (lat_lo, lat_hi) = _load_b1_b4_tail_metrics(results_dir)
    generate_fig1_architecture(results_dir, out_dir, lat_lo, lat_hi)
    generate_fig2_empirical(results_dir, out_dir, tail_data, is_cert)


if __name__ == "__main__":
    main()
