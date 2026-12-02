import numpy as np
import pandas as pd


def calculate_step(depth: np.ndarray) -> float:
    """
    Средний шаг дискретизации глубины.
    """

    differences = np.diff(depth)

    if len(differences) == 0:
        raise ValueError(
            "Недостаточно точек глубины."
        )

    return float(np.median(differences))


def pixel_to_depth(
    pixel,
    h1: float,
    step: float,
):
    """
    Перевод координаты пикселя в глубину.
    """

    return h1 + pixel * step


def get_nearest_inclination(
    depth: float,
    incl_depth,
    incl_angle,
):
    """
    Получает угол скважины,
    ближайший к заданной глубине.
    """

    incl_depth = np.asarray(
        incl_depth,
        dtype=float,
    )

    incl_angle = np.asarray(
        incl_angle,
        dtype=float,
    )

    index = np.argmin(
        np.abs(incl_depth - depth)
    )

    return float(incl_angle[index])

#11.10 Внесены изменения для того чтоб убрать модуль
def calculate_true_dip(
    amplitude,
    x_center_pixel,
    h1,
    step,
    incl_depth,
    incl_angle,
    borehole_diameter,
    borehole_radius,
):
    """
    Направленный угол по существующей расчётной схеме.

    Важно:
    - амплитуда и effective_length должны иметь одинаковые единицы;
    - знак амплитуды должен соответствовать принятому направлению;
    - формула не выполняет полный пространственный поворот плоскости.
    """
    depth = pixel_to_depth(
        x_center_pixel,
        h1,
        step,
    )

    well_angle = get_nearest_inclination(
        depth,
        incl_depth,
        incl_angle,
    )

    amplitude = float(amplitude)

    effective_length = (
        2.0 * float(borehole_radius)
        + float(borehole_diameter)
    )

    if not np.isfinite(amplitude):
        raise ValueError("Амплитуда должна быть конечным числом.")

    if not np.isfinite(effective_length) or effective_length <= 0:
        raise ValueError("Расчётный размер должен быть положительным.")

    if abs(amplitude) < 1e-6:
        apparent_angle = np.nan
        true_angle = np.nan
    else:
        apparent_angle = float(
            np.degrees(
                np.arctan(effective_length / amplitude)
            )
        )

        true_angle = apparent_angle + 90.0 - well_angle

    return {
        "depth_xm": depth,
        "amplitude_A": amplitude,
        "well_angle": well_angle,
        "app_dip": apparent_angle,
        "true_dip": true_angle,
    }


def calculate_results(
    sinusoids,
    depth,
    h1,
    incl_data,
    borehole_diameter,
    borehole_radius,
):
    """
    Формирует итоговую таблицу результатов.
    """

    step = calculate_step(depth)

    results = []

    for index, (
        amplitude,
        phase,
        x_center,
    ) in enumerate(sinusoids, start=1):
        result = calculate_true_dip(
            amplitude=amplitude,
            x_center_pixel=x_center,
            h1=h1,
            step=step,
            incl_depth=incl_data["depth"].to_numpy(),
            incl_angle=incl_data["angle"].to_numpy(),
            borehole_diameter=borehole_diameter,
            borehole_radius=borehole_radius,
        )

        result["id"] = index
        result["phase"] = phase
        result["x_center_pixel"] = x_center

        results.append(result)

    columns = [
        "id",
        "depth_xm",
        "amplitude_A",
        "well_angle",
        "app_dip",
        "true_dip",
        "phase",
        "x_center_pixel",
    ]

    return pd.DataFrame(
        results,
        columns=columns,
    )