from pathlib import Path

import lasio
import pandas as pd


def get_null_value(las_file) -> float:
    """
    Получает NULL-значение из LAS-файла.
    """
    try:
        null_value = las_file.well["NULL"].value

        if null_value is not None:
            return float(null_value)

    except Exception:
        pass

    return -999.25


def load_las_data(
    filename: Path,
    h1: float,
    h2: float,
    data_cols: tuple[str, ...],
):
    """
    Загружает LAS и выбирает заданный интервал глубин.
    """

    if not filename.exists():
        raise FileNotFoundError(
            f"LAS-файл не найден: {filename}"
        )

    las_file = lasio.read(str(filename))
    data = las_file.df().reset_index()

    depth_column = data.columns[0]

    if depth_column != "DEPT":
        data = data.rename(
            columns={depth_column: "DEPT"}
        )

    missing_columns = [
        col for col in data_cols
        if col not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "В LAS-файле отсутствуют каналы: "
            + ", ".join(missing_columns)
        )

    selected = data.loc[
        data["DEPT"].between(h1, h2),
        ["DEPT", *data_cols],
    ].copy()

    if selected.empty:
        raise ValueError(
            f"В интервале {h1}–{h2} м нет данных."
        )

    selected = selected.sort_values("DEPT")
    selected = selected.reset_index(drop=True)

    return las_file, selected


def load_inclination(filename: Path):
    """
    Загружает файл инклинации.
    Ожидается две колонки:
    глубина TAB угол
    """

    if not filename.exists():
        raise FileNotFoundError(
            f"Файл инклинации не найден: {filename}"
        )

    incl_data = pd.read_csv(
        filename,
        sep="\t",
        header=None,
        names=["depth", "angle"],
    )

    incl_data["depth"] = pd.to_numeric(
        incl_data["depth"],
        errors="coerce",
    )

    incl_data["angle"] = pd.to_numeric(
        incl_data["angle"],
        errors="coerce",
    )

    incl_data = incl_data.dropna()
    incl_data = incl_data.sort_values("depth")
    incl_data = incl_data.reset_index(drop=True)

    if incl_data.empty:
        raise ValueError(
            "Файл инклинации не содержит корректных данных."
        )

    return incl_data


def save_dataframe_to_csv(
    dataframe: pd.DataFrame,
    filename: Path,
):
    filename.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(filename, index=True)


def save_results_to_excel(
    results: pd.DataFrame,
    filename: Path,
):
    filename.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(
        filename,
        engine="openpyxl",
    ) as writer:
        results.to_excel(
            writer,
            sheet_name="Пласты",
            index=False,
        )

        worksheet = writer.sheets["Пласты"]

        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter

            for cell in column:
                value_length = len(str(cell.value))
                max_length = max(
                    max_length,
                    value_length,
                )

            worksheet.column_dimensions[
                column_letter
            ].width = min(max_length + 2, 30)