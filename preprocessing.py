import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import savgol_filter


def replace_null_values(
    data: np.ndarray,
    null_value: float,
) -> np.ndarray:
    """
    Заменяет NULL-значения на NaN.
    """

    result = data.astype(float).copy()

    null_mask = np.isclose(
        result,
        null_value,
        atol=0.01,
    )

    result[null_mask] = np.nan

    return result


def fill_nan_by_channel(
    data: np.ndarray,
) -> np.ndarray:
    """
    Заполняет пропуски интерполяцией по каждой строке.
    data имеет форму:
    количество каналов × количество глубин.
    """

    result = data.astype(float).copy()

    for row_index in range(result.shape[0]):
        row = result[row_index]
        valid = np.isfinite(row)

        if valid.sum() == 0:
            raise ValueError(
                f"Канал {row_index} полностью пустой."
            )

        if valid.sum() == 1:
            row[:] = row[valid][0]
            continue

        x = np.arange(len(row))

        result[row_index] = np.interp(
            x,
            x[valid],
            row[valid],
        )

    return result


def prepare_image_data(
    dataframe,
    data_cols,
    null_value,
):
    """
    Переводит DataFrame в массив:
    каналы × глубины.
    """

    image = dataframe[list(data_cols)].to_numpy(
        dtype=float
    ).T

    image = replace_null_values(
        image,
        null_value,
    )

    image = fill_nan_by_channel(image)

    return image


def make_odd(value: int) -> int:
    """
    Возвращает нечётное положительное число.
    """

    value = max(3, int(value))

    if value % 2 == 0:
        value += 1

    return value


def filter_savgol(
    image: np.ndarray,
    window_length: int,
    polyorder: int,
) -> np.ndarray:
    """
    Фильтрация каждой строки изображения.
    """

    window_length = make_odd(window_length)

    if window_length <= polyorder:
        window_length = make_odd(
            polyorder + 2
        )

    if window_length > image.shape[1]:
        window_length = make_odd(
            image.shape[1] - 1
        )

    if window_length <= polyorder:
        raise ValueError(
            "Размер окна Savitzky–Golay слишком большой "
            "для количества точек."
        )

    filtered = np.zeros_like(image)

    for row_index in range(image.shape[0]):
        filtered[row_index] = savgol_filter(
            image[row_index],
            window_length=window_length,
            polyorder=polyorder,
            mode="interp",
        )

    return filtered


def binarize_image(
    image: np.ndarray,
    window_size: int,
    offset: float = 0.0,
) -> np.ndarray:
    window_size = max(3, int(window_size))
    sigma = window_size / 6.0

    local_threshold = gaussian_filter1d(
        image,
        sigma=sigma,
        axis=1,
        mode="reflect",
    )

    return np.where(
        image > local_threshold + offset,
        1,
        0,
    ).astype(np.uint8)



def find_vertical_boundaries(
    binary_mask: np.ndarray,
) -> np.ndarray:
    """
    Находит точки перехода 0 -> 1 и 1 -> 0.
    """

    boundaries = np.zeros_like(
        binary_mask,
        dtype=bool,
    )

    for row_index in range(
        binary_mask.shape[0]
    ):
        changes = np.diff(
            binary_mask[row_index]
        ) != 0

        positions = np.where(changes)[0]

        boundaries[
            row_index,
            positions,
        ] = True

    return boundaries


def robust_normalize_by_sector(
    image: np.ndarray,
) -> np.ndarray:
    """
    Робастная нормализация каждого сектора отдельно.

    Это уменьшает влияние различий базового уровня
    и разброса значений между секторами.
    """

    median = np.nanmedian(
        image,
        axis=1,
        keepdims=True,
    )

    mad = np.nanmedian(
        np.abs(image - median),
        axis=1,
        keepdims=True,
    )

    robust_std = 1.4826 * mad

    normalized = (
        image - median
    ) / np.maximum(
        robust_std,
        1e-8,
    )

    return normalized


def denoise_image_for_edges(
    image: np.ndarray,
    median_size: int = 5,
    savgol_window: int = 21,
    savgol_order: int = 2,
) -> np.ndarray:
    """
    Очистка имиджа для поиска границ.

    1. Медианный фильтр убирает одиночные выбросы.
    2. Savitzky-Golay мягко сглаживает профиль
       вдоль глубины в каждом секторе.

    Фильтрация выполняется вдоль глубины и не смешивает
    значения между азимутальными секторами.
    """

    median_size = max(
        1,
        int(median_size),
    )

    if median_size % 2 == 0:
        median_size += 1

    median_filtered = median_filter(
        image,
        size=(1, median_size),
        mode="nearest",
    )

    savgol_window = max(
        int(savgol_window),
        savgol_order + 3,
    )

    if savgol_window % 2 == 0:
        savgol_window += 1

    if savgol_window >= image.shape[1]:
        savgol_window = image.shape[1] - 1

    if savgol_window % 2 == 0:
        savgol_window -= 1

    if savgol_window <= savgol_order:
        raise ValueError(
            "Окно edge-фильтра слишком мало "
            "для выбранного порядка полинома."
        )

    denoised = np.empty_like(
        median_filtered,
        dtype=float,
    )

    for sector_index in range(
        median_filtered.shape[0]
    ):
        denoised[sector_index] = savgol_filter(
            median_filtered[sector_index],
            window_length=savgol_window,
            polyorder=savgol_order,
            mode="interp",
        )

    return denoised


def calculate_depth_gradient(
    image: np.ndarray,
    depth_step: float,
) -> np.ndarray:
    """
    Вычисляет абсолютный градиент по глубине.

    Большие значения означают быстрый контраст
    плотности и являются кандидатами на границы пластов.
    """

    if depth_step <= 0:
        raise ValueError(
            "Шаг глубины должен быть положительным."
        )

    gradient = np.gradient(
        image,
        depth_step,
        axis=1,
    )

    return np.abs(gradient)


def threshold_edges_by_quantile(
    gradient: np.ndarray,
    quantile: float = 0.93,
) -> np.ndarray:
    """
    Оставляет точки с сильным градиентом.

    Порог определяется отдельно для каждого сектора,
    поэтому метод меньше зависит от абсолютного масштаба
    и разного шума по секторам.
    """

    if not 0.0 < quantile < 1.0:
        raise ValueError(
            "quantile должен быть между 0 и 1."
        )

    thresholds = np.quantile(
        gradient,
        quantile,
        axis=1,
        keepdims=True,
    )

    return gradient >= thresholds


def create_edge_mask(
    image: np.ndarray,
    depth_step: float,
    median_size: int = 5,
    savgol_window: int = 21,
    savgol_order: int = 2,
    quantile: float = 0.93,
):
    """
    Формирует альтернативную маску границ.

    Возвращает:
    normalized_image — нормализованный имидж;
    denoised_image   — имидж после фильтрации;
    gradient_image   — модуль градиента по глубине;
    edge_mask        — бинарная маска вероятных границ.
    """

    normalized_image = robust_normalize_by_sector(
        image
    )

    denoised_image = denoise_image_for_edges(
        image=normalized_image,
        median_size=median_size,
        savgol_window=savgol_window,
        savgol_order=savgol_order,
    )

    gradient_image = calculate_depth_gradient(
        image=denoised_image,
        depth_step=depth_step,
    )

    edge_mask = threshold_edges_by_quantile(
        gradient=gradient_image,
        quantile=quantile,
    )

    return (
        normalized_image,
        denoised_image,
        gradient_image,
        edge_mask,
    )