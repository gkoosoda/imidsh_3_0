import logging
from pathlib import Path
import numpy as np
from section import save_section_image
import pandas as pd

from calculations import calculate_results
from detection import extract_sinusoids_robust
from export import (
    save_filtered_image,
    save_result_image,
)
from io_data import (
    load_inclination,
    load_las_data,
    save_dataframe_to_csv,
    save_results_to_excel,
)
from preprocessing import (
    binarize_image,
    find_vertical_boundaries,
    create_edge_mask,
    filter_savgol,
    prepare_image_data,
)
from report import generate_pdf_report


def run_processing(
    las_file: Path,
    incl_file: Path,
    output_dir: Path,
    fonts_dir: Path,
    h1: float,
    h2: float,
    data_cols: tuple[str, ...],
    savgol_window: int,
    savgol_order: int,
    binary_window: int,
    binary_offset: float,
    borehole_diameter: float,
    borehole_radius: float,
    max_amplitude: float,
    residual_threshold: float,
    minimum_inliers: int,
    minimum_distance: float,
    section_start_tvd: float = 0.0,
    section_dip_sign: int = 1,
    section_half_width: float = 25.0,
    section_fill_bands: bool = True,
):
    """
    Запускает полный цикл обработки.
    Возвращает словарь с результатами
    и путями к выходным файлам.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logging.info("Загрузка LAS-файла")

    las_data, selected_data = load_las_data(
        filename=las_file,
        h1=h1,
        h2=h2,
        data_cols=data_cols,
    )

    try:
        null_value = float(
            las_data.well["NULL"].value
        )
    except Exception:
        null_value = -999.25

    depth = selected_data["DEPT"].to_numpy(
        dtype=float
    )

    image = prepare_image_data(
        dataframe=selected_data,
        data_cols=data_cols,
        null_value=null_value,
    )

    filtered_image = filter_savgol(
        image=image,
        window_length=savgol_window,
        polyorder=savgol_order,
    )


    logging.info("Бинаризация плотности")

    binary_mask = binarize_image(
        image=filtered_image,
        window_size=binary_window,
        offset=binary_offset,
    )

    boundaries = find_vertical_boundaries(binary_mask)

    sinusoids = extract_sinusoids_robust(
        boundaries_matrix=boundaries,
        max_amplitude=max_amplitude,
        residual_threshold=residual_threshold,
        minimum_inliers=minimum_inliers,
        minimum_distance=minimum_distance,
    )

    incl_data = load_inclination(
        incl_file
    )

    results = calculate_results(
        sinusoids=sinusoids,
        depth=depth,
        h1=h1,
        incl_data=incl_data,
        borehole_diameter=borehole_diameter,
        borehole_radius=borehole_radius,
    )

    # This detector returns half of the amplitude of its fitted model.
    # Restore it for DISPLAY ONLY; calculate_results above is unchanged.
    display_sinusoids = [(2.0 * a, phase, center) for a, phase, center in sinusoids]
    statistics_raw = selected_data[list(data_cols)].to_numpy(dtype=float).T.copy()
    invalid = ~np.isfinite(statistics_raw)
    if np.isfinite(null_value):
        invalid |= np.isclose(statistics_raw, null_value, atol=0.01, rtol=0)
    statistics_raw[invalid] = np.nan

    raw_image_path = output_dir / "filtered_image.png"
    result_image_path = output_dir / "result_image.png"
    section_image_path = output_dir / "section_image.png"

    save_filtered_image(
        image=filtered_image,
        depth=depth,
        output_path=raw_image_path,
        channel_names=data_cols,
    )

    save_result_image(
        binary_mask=binary_mask,
        sinusoids=display_sinusoids,
        depth=depth,
        h1=h1,
        h2=h2,
        output_path=result_image_path,
    )

    save_section_image(
        results=results,
        incl_data=incl_data,
        md_min=h1,
        md_max=h2,
        output_path=section_image_path,
        start_tvd=section_start_tvd,
        dip_sign=section_dip_sign,
        half_width=section_half_width,
        fill_bands=section_fill_bands,
    )

        
    save_result_image(
        binary_mask=binary_mask,
        sinusoids=display_sinusoids,
        depth=depth,
        h1=h1,
        h2=h2,
        output_path=result_image_path,
    )

    binary_mask_dataframe = pd.DataFrame(
        binary_mask.T,
        columns=[
            f"{column}_mask"
            for column in data_cols
        ],
    )

    binary_mask_dataframe.insert(
        0,
        "DEPT",
        depth,
    )

    mask_path = (
        output_dir / "binary_mask.csv"
    )

    save_dataframe_to_csv(
        dataframe=binary_mask_dataframe,
        filename=mask_path,
    )

    excel_path = (
        output_dir
        / "Результаты_расчетов_пластов.xlsx"
    )

    save_results_to_excel(
        results=results,
        filename=excel_path,
    )

    pdf_path = (
        output_dir
        / "Отчет_по_имиджу.pdf"
    )

    generate_pdf_report(
        pdf_filename=pdf_path,
        raw_image_path=raw_image_path,
        result_image_path=result_image_path,
        results_data=results,
        h1=h1,
        h2=h2,
        fonts_dir=fonts_dir,
    )

    return {
        "results": results,
        "filtered_image": raw_image_path,
        "result_image": result_image_path,
        "binary_mask": mask_path,
        "excel": excel_path,
        "pdf": pdf_path,
        "sinusoids_count": len(sinusoids),
        "section_image": section_image_path,
        "interpretation_payload": {
            "depth": depth.copy(), "raw": statistics_raw,
            "filtered": filtered_image.copy(), "binary": binary_mask.copy(),
            "models": display_sinusoids, "results": results.copy(),
        },
    }
