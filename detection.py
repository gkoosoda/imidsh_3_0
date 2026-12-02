import numpy as np
from scipy.optimize import curve_fit


def wave_func(
    y_sensor,
    amplitude,
    phase,
    x_center,
):
    """
    Синусоидальная модель имиджа.
    """

    phase_sensor = (
        y_sensor / 8.0
    ) * 2.0 * np.pi

    return (
        amplitude
        * np.sin(phase_sensor - phase)
        + x_center
    )


def check_intersection(
    sinusoid_1,
    sinusoid_2,
    y_range,
):
    """
    Проверяет пересечение двух синусоид.
    """

    x1 = wave_func(
        y_range,
        *sinusoid_1,
    )

    x2 = wave_func(
        y_range,
        *sinusoid_2,
    )

    difference = x1 - x2

    has_intersection = (
        np.any(difference > 0)
        and np.any(difference < 0)
    )

    minimum_distance = np.min(
        np.abs(difference)
    )

    return (
        has_intersection,
        minimum_distance,
    )


def extract_sinusoids_robust(
    boundaries_matrix: np.ndarray,
    max_amplitude: float = 45.0,
    residual_threshold: float = 3.0,
    minimum_inliers: int = 5,
    minimum_distance: float = 9.0,
):
    """
    Поиск синусоид по точкам границ.
    """

    height, width = boundaries_matrix.shape

    points_y, points_x = np.where(
        boundaries_matrix > 0
    )

    if len(points_x) == 0:
        return []

    all_candidates = []

    step_search = 12

    for x_center in range(
        15,
        max(15, width - 15),
        step_search,
    ):
        local_mask = (
            np.abs(points_x - x_center) <= 25
        )

        sub_y = points_y[local_mask]
        sub_x = points_x[local_mask]

        if len(sub_x) < minimum_inliers:
            continue

        unique_sensors = np.unique(sub_y)

        if len(unique_sensors) < 4:
            continue

        best_inliers = 0
        best_rmse = np.inf
        best_parameters = None

        for _ in range(50):
            selected_sensors = np.random.choice(
                unique_sensors,
                size=min(5, len(unique_sensors)),
                replace=False,
            )

            sample_indices = []

            for sensor in selected_sensors:
                sensor_indices = np.where(
                    sub_y == sensor
                )[0]

                if len(sensor_indices) > 0:
                    sample_indices.append(
                        np.random.choice(
                            sensor_indices
                        )
                    )

            if len(sample_indices) < 4:
                continue

            sample_y = sub_y[sample_indices]
            sample_x = sub_x[sample_indices]

            try:
                parameters, _ = curve_fit(
                    wave_func,
                    sample_y,
                    sample_x,
                    p0=[
                        0.0,
                        0.0,
                        x_center,
                    ],
                    bounds=(
                        [
                            -max_amplitude,
                            -np.pi,
                            x_center - 20,
                        ],
                        [
                            max_amplitude,
                            np.pi,
                            x_center + 20,
                        ],
                    ),
                    maxfev=350,
                )

            except Exception:
                continue

            predicted_x = wave_func(
                sub_y,
                *parameters,
            )

            residuals = np.abs(
                sub_x - predicted_x
            )

            inlier_mask = (
                residuals < residual_threshold
            )

            inliers = int(
                np.sum(inlier_mask)
            )

            if inliers < minimum_inliers:
                continue

            rmse = float(
                np.sqrt(
                    np.mean(
                        (
                            sub_x[inlier_mask]
                            - predicted_x[inlier_mask]
                        ) ** 2
                    )
                )
            )

            if (
                inliers > best_inliers
                or (
                    inliers == best_inliers
                    and rmse < best_rmse
                )
            ):
                best_inliers = inliers
                best_rmse = rmse
                best_parameters = parameters

        if best_parameters is not None:
            amplitude, phase, x_center_fit = (
                best_parameters
            )

            score = (
                best_inliers
                / (best_rmse + 0.1)
            )

            all_candidates.append(
                (
                    float(amplitude),
                    float(phase),
                    float(x_center_fit),
                    float(score),
                )
            )

    all_candidates.sort(
        key=lambda item: item[3],
        reverse=True,
    )

    selected = []
    y_eval = np.linspace(0, 7, 50)

    for candidate in all_candidates:
        candidate_parameters = candidate[:3]
        is_duplicate = False

        for existing in selected:
            existing_parameters = existing[:3]

            intersects, min_distance_found = (
                check_intersection(
                    candidate_parameters,
                    existing_parameters,
                    y_eval,
                )
            )

            if (
                intersects
                or min_distance_found < minimum_distance
            ):
                is_duplicate = True
                break

        if not is_duplicate:
            selected.append(candidate)

    selected.sort(
        key=lambda item: item[2]
    )

    return [
        (
            amplitude / 2.0,
            phase,
            x_center,
        )
        for amplitude, phase, x_center, _ in selected
    ]