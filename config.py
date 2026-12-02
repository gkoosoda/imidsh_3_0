from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


@dataclass
class Config:
    las_file: Path = BASE_DIR / "data" / "First.las"
    incl_file: Path = BASE_DIR / "data" / "INCL.csv"

    output_dir: Path = BASE_DIR / "output"
    fonts_dir: Path = BASE_DIR / "fonts"

    h1: float = 3200.0
    h2: float = 3400.0

    data_cols: tuple[str, ...] = (
        "ALCD1H",
        "ALCD2H",
        "ALCD3H",
        "ALCD4H",
        "ALCD5H",
        "ALCD6H",
        "ALCD7H",
        "ALCD8H",
    )

    savgol_window: int = 51
    savgol_order: int = 3
        # Режимы:
    # "density" — текущая бинаризация плотности.
    # "edges"   — новый режим: границы по градиенту.
    min_layer_thickness: float = 5.0
    binary_window: int = 300

    borehole_diameter: float = 0.1556
    borehole_radius: float = 0.04572

    max_amplitude: float = 45.0
    residual_threshold: float = 3.0
    minimum_inliers: int = 5
    minimum_sinusoid_distance: float = 9.0
    binary_offset: float = 0.0125
    pdf_name: str = "Отчет_по_имиджу.pdf"
    excel_name: str = "Результаты_расчетов_пластов.xlsx"

    def prepare_directories(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)