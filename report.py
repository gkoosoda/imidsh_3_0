from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import (
    ParagraphStyle,
    getSampleStyleSheet,
)
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
def create_pdf_image(
    image_path: Path,
    max_width: float,
    max_height: float,
):
    """
    Загружает изображение и вписывает его
    в заданную область без искажения пропорций.
    """

    with PILImage.open(image_path) as image:
        image_width, image_height = image.size

    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            f"Некорректный размер изображения: "
            f"{image_path}"
        )

    scale = min(
        max_width / image_width,
        max_height / image_height,
    )

    result_width = image_width * scale
    result_height = image_height * scale

    return Image(
        str(image_path),
        width=result_width,
        height=result_height,
    )

def register_pdf_fonts(
    fonts_dir: Path,
):
    """
    Регистрирует шрифты с поддержкой кириллицы.
    """

    regular_path = fonts_dir / "DejaVuSans.ttf"
    bold_path = fonts_dir / "DejaVuSans-Bold.ttf"

    if not regular_path.exists():
        raise FileNotFoundError(
            f"Не найден шрифт: {regular_path}"
        )

    if not bold_path.exists():
        raise FileNotFoundError(
            f"Не найден шрифт: {bold_path}"
        )

    pdfmetrics.registerFont(
        TTFont(
            "DejaVuSans",
            str(regular_path),
        )
    )

    pdfmetrics.registerFont(
        TTFont(
            "DejaVuSans-Bold",
            str(bold_path),
        )
    )


def generate_pdf_report(
    pdf_filename: Path,
    raw_image_path: Path,
    result_image_path: Path,
    results_data,
    h1: float,
    h2: float,
    fonts_dir: Path,
):
    """
    Создаёт итоговый PDF-отчёт.
    """

    register_pdf_fonts(fonts_dir)

    doc = SimpleDocTemplate(
        str(pdf_filename),
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "Title",
        parent=styles["Heading1"],
        fontName="DejaVuSans-Bold",
        fontSize=14,
        leading=18,
        textColor=colors.HexColor(
            "#1A2B4C"
        ),
    )

    section_style = ParagraphStyle(
        "Section",
        parent=styles["Heading2"],
        fontName="DejaVuSans-Bold",
        fontSize=10,
        leading=13,
        textColor=colors.HexColor(
            "#2C3E50"
        ),
    )

    story = []

    story.append(
        Paragraph(
            f"Отчёт по интерпретации имиджа "
            f"({h1:.1f}–{h2:.1f} м)",
            title_style,
        )
    )

    story.append(Spacer(1, 5))

    if raw_image_path.exists():
        story.append(
            Paragraph(
                "1. Отфильтрованный имидж",
                section_style,
            )
        )

        story.append(
            create_pdf_image(
                image_path=raw_image_path,
                max_width=260 * mm,
                max_height=45 * mm,
            )
        )

        story.append(Spacer(1, 5))

    if result_image_path.exists():
        story.append(
            Paragraph(
                "2. Бинаризация и выделение синусоид",
                section_style,
            )
        )

        story.append(
            create_pdf_image(
                image_path=result_image_path,
                max_width=260 * mm,
                max_height=45 * mm,
            )
        )

        story.append(Spacer(1, 5))

    story.append(
        Paragraph(
            "3. Результаты расчёта углов падения",
            section_style,
        )
    )

    table_data = [[
        "№",
        "Глубина, м",
        "A, px",
        "Угол скважины, °",
        "Кажущийся угол, °",
        "Истинный угол, °",
    ]]

    for _, row in results_data.iterrows():
        table_data.append([
            str(int(row["id"])),
            f"{row['depth_xm']:.2f}",
            f"{row['amplitude_A']:.2f}",
            f"{row['well_angle']:.2f}",
            f"{row['app_dip']:.2f}",
            f"{row['true_dip']:.2f}",
        ])

    table = Table(
        table_data,
        colWidths=[
            12 * mm,
            30 * mm,
            25 * mm,
            38 * mm,
            38 * mm,
            38 * mm,
        ],
        repeatRows=1,
    )

    table.setStyle(TableStyle([
        (
            "BACKGROUND",
            (0, 0),
            (-1, 0),
            colors.HexColor("#2C3E50"),
        ),
        (
            "TEXTCOLOR",
            (0, 0),
            (-1, 0),
            colors.white,
        ),
        (
            "FONTNAME",
            (0, 0),
            (-1, -1),
            "DejaVuSans",
        ),
        (
            "FONTNAME",
            (0, 0),
            (-1, 0),
            "DejaVuSans-Bold",
        ),
        (
            "FONTSIZE",
            (0, 0),
            (-1, -1),
            7,
        ),
        (
            "ALIGN",
            (0, 0),
            (-1, -1),
            "CENTER",
        ),
        (
            "VALIGN",
            (0, 0),
            (-1, -1),
            "MIDDLE",
        ),
        (
            "GRID",
            (0, 0),
            (-1, -1),
            0.4,
            colors.HexColor("#BDC3C7"),
        ),
        (
            "ROWBACKGROUNDS",
            (0, 1),
            (-1, -1),
            [
                colors.white,
                colors.HexColor("#F2F4F4"),
            ],
        ),
    ]))

    story.append(table)

    doc.build(story)

    print(
        f"PDF сохранён: {pdf_filename.resolve()}"
    )