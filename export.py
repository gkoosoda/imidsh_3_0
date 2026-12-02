from pathlib import Path
from image_geometry import curve_depth

import matplotlib.pyplot as plt
import numpy as np


def create_rgb_binary_image(
    binary_mask: np.ndarray,
) -> np.ndarray:
    """
    Создаёт RGB-изображение бинарной маски.

    Нулевой класс — красный.
    Единичный класс — зелёный.
    """

    rgb = np.zeros(
        (
            binary_mask.shape[0],
            binary_mask.shape[1],
            3,
        ),
        dtype=float,
    )

    rgb[binary_mask == 0] = [
        1.0,
        0.0,
        0.0,
    ]

    rgb[binary_mask == 1] = [
        0.0,
        1.0,
        0.0,
    ]

    return rgb


def save_filtered_image(
    image,
    depth,
    output_path: Path,
    channel_names,
):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.figure(figsize=(16, 4))

    plt.imshow(
        image,
        aspect="auto",
        cmap="viridis",
        extent=[
            depth.min(),
            depth.max(),
            len(channel_names) - 0.5,
            -0.5,
        ],
    )

    plt.xlabel("Глубина, м")
    plt.ylabel("Секторы")
    plt.yticks(
        range(len(channel_names)),
        channel_names,
    )

    plt.title(
        "Исходный отфильтрованный имидж"
    )

    plt.grid(
        True,
        alpha=0.2,
        color="white",
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def save_result_image(
    binary_mask,
    sinusoids,
    depth,
    h1,
    h2,
    output_path: Path,
):
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rgb = create_rgb_binary_image(
        binary_mask
    )

    plt.figure(figsize=(16, 4))

    plt.imshow(
        rgb,
        interpolation="nearest",
        aspect="auto",
        origin="upper",
        extent=[
            float(depth[0]),
            float(depth[-1]),
            binary_mask.shape[0] - 0.5,
            -0.5,
        ],
    )

    y_range = np.linspace(
        -0.5,
        binary_mask.shape[0] - 0.5,
        200,
    )

    for parameters in sinusoids:
        y_range, x_depth = curve_depth(parameters, binary_mask.shape[0], depth)

        plt.plot(
            x_depth,
            y_range,
            color="blue",
            linewidth=1.5,
        )

    plt.xlabel("Глубина, м")
    plt.ylabel("Секторы")
    plt.title(
        f"Бинаризация и выделенные пласты "
        f"({len(sinusoids)} объектов)"
    )

    plt.grid(
        True,
        alpha=0.3,
        color="white",
        linestyle="--",
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
