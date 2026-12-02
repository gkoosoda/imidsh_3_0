from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.ndimage import median_filter

def compute_trajectory(
    incl_depth,
    incl_angle,
    md_min: float,
    md_max: float,
    step: float = 1.0,
    start_tvd: float = 0.0,
):
    """
    Траектория по методу среднего угла (только зенитный угол).
    Интегрирование идёт от первой станции инклинометрии,
    затем результат обрезается по [md_min, md_max].
    VS отсчитывается от md_min.
    """

    incl_depth = np.asarray(incl_depth, dtype=float)
    incl_angle = np.asarray(incl_angle, dtype=float)

    md_start = min(incl_depth[0], md_min)
    md_full = np.arange(
        md_start,
        md_max + step,
        step,
    )

    inc = np.radians(
        np.interp(md_full, incl_depth, incl_angle)
    )

    d_md = np.diff(md_full)
    avg_inc = 0.5 * (inc[1:] + inc[:-1])

    tvd = start_tvd + np.concatenate(
        [[0.0], np.cumsum(d_md * np.cos(avg_inc))]
    )
    vs = np.concatenate(
        [[0.0], np.cumsum(d_md * np.sin(avg_inc))]
    )

    mask = (md_full >= md_min) & (md_full <= md_max)

    md = md_full[mask]
    tvd = tvd[mask]
    vs = vs[mask] - vs[mask][0]

    return md, vs, tvd


def normalize_dip(dip_deg: float, sign: int = 1) -> float:
    """
    Приводит угол к диапазону (-90, 90].
    Положительный: пласт погружается вдоль +VS.
    sign=-1 переворачивает знак, если соглашение
    расчёта углов противоположное.
    """

    dip = float(dip_deg) % 180.0

    if dip > 90.0:
        dip -= 180.0

    return sign * dip


def smooth_dips(dips, window: int = 7, threshold: float = 15.0):
    """
    Скользящая медиана по пластам (в порядке глубины).
    Возвращает сглаженные углы и маску «своих» пластов.
    """

    dips = np.asarray(dips, dtype=float)

    if len(dips) < 3:
        return dips.copy(), np.ones(len(dips), dtype=bool)

    window = max(3, int(window))

    if window % 2 == 0:
        window += 1

    max_window = len(dips) if len(dips) % 2 == 1 else len(dips) - 1
    window = min(window, max_window)

    median = median_filter(dips, size=window, mode="nearest")
    inliers = np.abs(dips - median) <= threshold

    return median, inliers


def save_section_image(
    results,
    incl_data,
    md_min: float,
    md_max: float,
    output_path: Path,
    start_tvd: float = 0.0,
    dip_sign: int = 1,
    tick_length: float = 12.0,
    vertical_exaggeration: float = 3.0,
    smooth_window: int = 7,
    outlier_threshold: float = 15.0,
    show_rejected: bool = True,
    vertical_half_window: float = 12.0,
    md_tick: float = 25.0,
    label_every: int = 0,
    **_unused,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    md, vs, tvd = compute_trajectory(
        incl_data["depth"].to_numpy(),
        incl_data["angle"].to_numpy(),
        md_min,
        md_max,
        start_tvd=start_tvd,
    )

    rows = results[
        np.isfinite(results["true_dip"])
        & results["depth_xm"].between(md[0], md[-1])
    ].sort_values("depth_xm")

    bed_md = rows["depth_xm"].to_numpy(dtype=float)
    bed_vs = np.interp(bed_md, md, vs)
    bed_tvd = np.interp(bed_md, md, tvd)

    raw_dips = np.array(
        [normalize_dip(v, dip_sign) for v in rows["true_dip"]]
    )

    smooth, inliers = smooth_dips(
        raw_dips,
        window=smooth_window,
        threshold=outlier_threshold,
    )

    n = len(bed_vs)

    gaps = np.full(n, np.inf)

    if n > 1:
        order = np.argsort(bed_vs)
        d = np.diff(bed_vs[order])
        left = np.concatenate([[np.inf], d])
        right = np.concatenate([d, [np.inf]])
        gaps[order] = np.minimum(left, right)

    x0 = vs.min() - 5.0
    x1 = vs.max() + 5.0

    tvd_center = 0.5 * (tvd.min() + tvd.max())
    y_half = max(
        vertical_half_window,
        0.5 * (tvd.max() - tvd.min()) + 8.0,
    )

    fig = Figure(figsize=(16, 7.5))
    FigureCanvasAgg(fig)

    grid = fig.add_gridspec(
        2, 1,
        height_ratios=[3.0, 1.0],
        hspace=0.3,
    )

    ax = fig.add_subplot(grid[0])
    ax_dip = fig.add_subplot(grid[1])

    ax.plot(
        vs, tvd,
        color="red",
        linewidth=2.6,
        label="Траектория",
        zorder=3,
    )

    tick_md = np.arange(
        np.ceil(md[0] / md_tick) * md_tick,
        md[-1] + 1,
        md_tick,
    )

    ax.plot(
        np.interp(tick_md, md, vs),
        np.interp(tick_md, md, tvd),
        "k.",
        markersize=5,
        zorder=5,
    )

    for m in tick_md:
        ax.annotate(
            f"{m:.0f}",
            (np.interp(m, md, vs), np.interp(m, md, tvd)),
            textcoords="offset points",
            xytext=(0, -13),
            fontsize=7,
            ha="center",
        )

    rejected_drawn = False

    for i in range(n):
        dip = raw_dips[i]
        cos_d = max(np.cos(np.radians(dip)), 0.17)

        half_len = min(
            tick_length / 2.0,
            0.45 * gaps[i] / cos_d,
        )

        dx = half_len * np.cos(np.radians(dip))
        dy = half_len * np.sin(np.radians(dip))

        xs = [bed_vs[i] - dx, bed_vs[i] + dx]
        ys = [bed_tvd[i] - dy, bed_tvd[i] + dy]

        if inliers[i]:
            ax.plot(
                xs, ys,
                color="black",
                linewidth=1.8,
                solid_capstyle="round",
                zorder=4,
            )
        elif show_rejected:
            ax.plot(
                xs, ys,
                color="gray",
                linewidth=1.0,
                linestyle="--",
                zorder=4,
                label=(
                    "Сомнительный угол"
                    if not rejected_drawn else None
                ),
            )
            rejected_drawn = True

        if label_every > 0 and i % label_every == 0:
            ax.annotate(
                f"{dip:.0f}°",
                (xs[1], ys[1]),
                textcoords="offset points",
                xytext=(3, -3),
                fontsize=7,
            )

    ax.set_xlim(x0, x1)
    ax.set_ylim(tvd_center + y_half, tvd_center - y_half)
    ax.set_aspect(vertical_exaggeration, adjustable="box")

    ax.set_xlabel("Горизонтальное смещение VS, м")
    ax.set_ylabel("TVD, м")
    ax.set_title(
        f"2D-разрез (MD {md_min:.0f}–{md_max:.0f} м): "
        f"пластов {n}, сомнительных {int((~inliers).sum())}; "
        f"вертикальный масштаб ×{vertical_exaggeration:g}"
    )
    ax.grid(True, alpha=0.25, linestyle="--")
    ax.legend(loc="lower left", fontsize=8)

    # ax_dip.plot(
    #     bed_vs, smooth,
    #     color="#a8691f",
    #     linewidth=1.5,
    #     label="Скользящая медиана",
    # )

    # ax_dip.scatter(
    #     bed_vs[inliers], raw_dips[inliers],
    #     s=18, color="#1f5fa8",
    #     label="Принятые углы",
    # )

    # ax_dip.scatter(
    #     bed_vs[~inliers], raw_dips[~inliers],
    #     s=30, color="red", marker="x",
    #     label="Сомнительные",
    # )

    # ax_dip.axhline(0.0, color="gray", linewidth=0.8)
    # ax_dip.set_xlim(x0, x1)
    # ax_dip.set_xlabel("Горизонтальное смещение VS, м")
    # ax_dip.set_ylabel("Угол падения, °")
    # ax_dip.grid(True, alpha=0.25, linestyle="--")
    # ax_dip.legend(loc="upper right", fontsize=8, ncol=3)

    fig.savefig(output_path, dpi=200, bbox_inches="tight")

    return int(inliers.sum()), int((~inliers).sum())