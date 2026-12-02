import os
import sys
from pathlib import Path
import ctypes
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtCore import (
    QObject,
    Qt,
    QThread,
    Signal,
)
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QDoubleSpinBox,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QComboBox,
)

from statistics_tab import StatisticsTab
from interpretation_viewer import ImageInterpretationViewer
from config import Config
from processing import run_processing


class ProcessingWorker(QObject):
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, parameters: dict):
        super().__init__()
        self.parameters = parameters

    def run(self):
        try:
            result = run_processing(
                **self.parameters
            )

            self.finished.emit(result)

        except Exception as error:
            self.error.emit(
                f"{type(error).__name__}: {error}"
            )


class ImageViewer(QWidget):
    def __init__(self, title: str):
        super().__init__()

        self.title = title

        self.image_label = QLabel(
            "Изображение пока не загружено"
        )

        self.image_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.image_label.setMinimumSize(
            500,
            300,
        )

        self.image_label.setStyleSheet(
            """
            QLabel {
                background-color: #202020;
                color: white;
                border: 1px solid #555555;
            }
            """
        )

        self.image_label.setScaledContents(
            False
        )

        layout = QVBoxLayout()
        layout.addWidget(
            self.image_label
        )

        self.setLayout(layout)

        self.current_pixmap = None

    def set_image(self, image_path: Path):
        if not image_path.exists():
            self.image_label.setText(
                f"Файл не найден:\n{image_path}"
            )
            return

        pixmap = QPixmap(str(image_path))

        if pixmap.isNull():
            self.image_label.setText(
                "Не удалось загрузить изображение"
            )
            return

        self.current_pixmap = pixmap
        self.update_scaled_image()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_scaled_image()

    def update_scaled_image(self):
        if self.current_pixmap is None:
            return

        scaled_pixmap = self.current_pixmap.scaled(
            self.image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.image_label.setPixmap(
            scaled_pixmap
        )


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.config = Config()
        self.config.prepare_directories()

        self.thread = None
        self.worker = None
        self.last_result = None

        self.setWindowTitle(
            "Автоматическая интерпретация имиджа"
        )
        icon_path = (
        Path(__file__).resolve().parent / "assets" / "icon.png"
        )

        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.resize(
            1400,
            850,
        )

        self.create_widgets()
        self.create_layout()

    def create_widgets(self):
        self.las_edit = QLineEdit(
            str(self.config.las_file)
        )

        self.incl_edit = QLineEdit(
            str(self.config.incl_file)
        )

        self.output_edit = QLineEdit(
            str(self.config.output_dir)
        )

        self.h1_spin = self.create_double_spin(
            self.config.h1,
            0,
            1_000_000,
            1,
        )

        self.h2_spin = self.create_double_spin(
            self.config.h2,
            0,
            1_000_000,
            1,
        )

        self.savgol_window_spin = (
            self.create_int_spin(
                self.config.savgol_window,
                3,
                10001,
                2,
            )
        )

        self.savgol_order_spin = (
            self.create_int_spin(
                self.config.savgol_order,
                1,
                10,
                1,
            )
        )

        self.binary_window_spin = (
            self.create_int_spin(
                self.config.binary_window,
                3,
                10001,
                10,
            )
        )

        self.binary_offset_spin = (
            self.create_double_spin(
                getattr(
                    self.config,
                    "binary_offset",
                    0.0,
                ),
                -1000,
                1000,
                0.01,
            )
        )





        self.run_button = QPushButton(
            "Запустить обработку"
        )

        self.run_button.clicked.connect(
            self.start_processing
        )

        self.open_pdf_button = QPushButton(
            "Открыть PDF"
        )

        self.open_pdf_button.setEnabled(
            False
        )

        self.open_pdf_button.clicked.connect(
            self.open_pdf
        )

        self.open_excel_button = QPushButton(
            "Открыть Excel"
        )

        self.open_excel_button.setEnabled(
            False
        )

        self.open_excel_button.clicked.connect(
            self.open_excel
        )

        self.open_folder_button = QPushButton(
            "Открыть папку результатов"
        )

        self.open_folder_button.setEnabled(
            True
        )

        self.open_folder_button.clicked.connect(
            self.open_output_folder
        )

        self.status_label = QLabel(
            "Готов к работе"
        )

        self.filtered_viewer = ImageViewer(
            "Отфильтрованный имидж"
        )

        self.result_viewer = ImageInterpretationViewer(self)

        self.section_viewer = ImageViewer(
            "2D-разрез скважины"
        )
        self.table = QTableWidget()

        self.table.setColumnCount(6)

        self.table.setHorizontalHeaderLabels([
            "№",
            "Глубина xm, м",
            "Амплитуда A, px",
            "Угол скважины, °",
            "Кажущийся угол, °",
            "Истинный угол, °",
        ])

        self.table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        self.table.horizontalHeader().setStretchLastSection(
            True
        )

        self.info_label = QLabel(
            "Результаты появятся после запуска"
        )

        self.tabs = QTabWidget()
        self.statistics_tab = StatisticsTab(self)
        self.statistics_button = QPushButton("Загрузить статистику")
        self.statistics_button.clicked.connect(self.load_statistics)

    @staticmethod
    def create_double_spin(
        value: float,
        minimum: float,
        maximum: float,
        step: float,
    ):
        widget = QDoubleSpinBox()

        widget.setRange(
            minimum,
            maximum,
        )

        widget.setSingleStep(step)
        widget.setValue(value)
        widget.setDecimals(4)

        return widget

    @staticmethod
    def create_int_spin(
        value: int,
        minimum: int,
        maximum: int,
        step: int,
    ):
        widget = QSpinBox()

        widget.setRange(
            minimum,
            maximum,
        )

        widget.setSingleStep(step)
        widget.setValue(value)

        return widget

    def create_layout(self):
        file_group = QGroupBox(
            "Файлы"
        )

        section_tab = QWidget()
        section_layout = QVBoxLayout()
        section_layout.addWidget(self.section_viewer)
        section_tab.setLayout(section_layout)

        self.tabs.addTab(
            section_tab,
            "2D-разрез",
        )

        file_form = QFormLayout()

        las_button = QPushButton(
            "Выбрать"
        )

        incl_button = QPushButton(
            "Выбрать"
        )

        output_button = QPushButton(
            "Выбрать"
        )

        las_button.clicked.connect(
            lambda: self.select_file(
                self.las_edit,
                "LAS (*.las)",
            )
        )

        incl_button.clicked.connect(
            lambda: self.select_file(
                self.incl_edit,
                "CSV/TXT (*.csv *.txt)",
            )
        )

        output_button.clicked.connect(
            lambda: self.select_directory(
                self.output_edit
            )
        )

        file_form.addRow(
            "LAS-файл:",
            self.create_row(
                self.las_edit,
                las_button,
            ),
        )

        file_form.addRow(
            "INCL-файл:",
            self.create_row(
                self.incl_edit,
                incl_button,
            ),
        )

        file_form.addRow(
            "Папка результатов:",
            self.create_row(
                self.output_edit,
                output_button,
            ),
        )

        file_group.setLayout(
            file_form
        )

        parameter_group = QGroupBox(
            "Параметры обработки"
        )

        parameter_form = QFormLayout()

        parameter_form.addRow(
            "Начальная глубина:",
            self.h1_spin,
        )

        parameter_form.addRow(
            "Конечная глубина:",
            self.h2_spin,
        )

        parameter_form.addRow(
            "Окно Savitzky–Golay:",
            self.savgol_window_spin,
        )

        parameter_form.addRow(
            "Порядок Savitzky–Golay:",
            self.savgol_order_spin,
        )

        parameter_form.addRow(
            "Окно бинаризации:",
            self.binary_window_spin,
        )

        parameter_form.addRow(
            "Offset бинаризации:",
            self.binary_offset_spin,
        )

        

        parameter_group.setLayout(
            parameter_form
        )

        self.tabs.addTab(self.statistics_tab, "Статистика")
        button_layout = QVBoxLayout()
        button_layout.addWidget(self.statistics_button)

        button_layout.addWidget(
            self.run_button
        )

        button_layout.addWidget(
            self.open_pdf_button
        )

        button_layout.addWidget(
            self.open_excel_button
        )

        button_layout.addWidget(
            self.open_folder_button
        )

        left_layout = QVBoxLayout()

        left_layout.addWidget(
            file_group
        )

        left_layout.addWidget(
            parameter_group
        )

        left_layout.addLayout(
            button_layout
        )

        left_layout.addWidget(
            self.status_label
        )

        left_layout.addStretch()

        left_widget = QWidget()
        left_widget.setLayout(
            left_layout
        )

        filtered_tab = QWidget()
        filtered_layout = QVBoxLayout()

        filtered_layout.addWidget(
            self.filtered_viewer
        )

        filtered_tab.setLayout(
            filtered_layout
        )

        result_tab = QWidget()
        result_layout = QVBoxLayout()

        result_layout.addWidget(
            self.result_viewer
        )

        result_tab.setLayout(
            result_layout
        )



        table_tab = QWidget()
        table_layout = QVBoxLayout()

        table_layout.addWidget(
            self.info_label
        )

        table_layout.addWidget(
            self.table
        )

        table_tab.setLayout(
            table_layout
        )

        self.tabs.addTab(
            filtered_tab,
            "Отфильтрованный имидж",
        )

        self.tabs.addTab(
            result_tab,
            "Планшет интерпретации",
        )

        self.tabs.addTab(
            table_tab,
            "Результаты",
        )

        main_layout = QHBoxLayout()

        main_layout.addWidget(
            left_widget,
            1,
        )

        main_layout.addWidget(
            self.tabs,
            3,
        )

        central_widget = QWidget()
        central_widget.setLayout(
            main_layout
        )

        self.setCentralWidget(
            central_widget
        )

    @staticmethod
    def create_row(
        line_edit,
        button,
    ):
        layout = QHBoxLayout()

        layout.addWidget(
            line_edit
        )

        layout.addWidget(
            button
        )

        widget = QWidget()
        widget.setLayout(layout)

        return widget

    @staticmethod
    def select_file(
        line_edit,
        file_filter,
    ):
        filename, _ = QFileDialog.getOpenFileName(
            None,
            "Выберите файл",
            "",
            file_filter,
        )

        if filename:
            line_edit.setText(filename)

    @staticmethod
    def select_directory(
        line_edit,
    ):
        directory = QFileDialog.getExistingDirectory(
            None,
            "Выберите папку",
        )

        if directory:
            line_edit.setText(directory)

    def load_statistics(self):
        self.tabs.setCurrentWidget(self.statistics_tab)
        self.statistics_tab.load_data(
            self.las_edit.text().strip(), self.h1_spin.value(),
            self.h2_spin.value(), self.config.data_cols,
        )

    def closeEvent(self, event):
        loader = self.statistics_tab.loader
        if (loader is not None and loader.isRunning()) or (
            self.thread is not None and self.thread.isRunning()
        ):
            QMessageBox.information(self, "Обработка", "Дождитесь завершения обработки перед закрытием.")
            event.ignore()
            return
        super().closeEvent(event)

    def start_processing(self):
        if self.thread is not None:
            QMessageBox.information(self, "Обработка", "Предыдущий поток ещё завершается.")
            return
        las_path = Path(
            self.las_edit.text()
        )

        incl_path = Path(
            self.incl_edit.text()
        )

        output_path = Path(
            self.output_edit.text()
        )

        if not las_path.exists():
            QMessageBox.warning(
                self,
                "Ошибка",
                "LAS-файл не найден.",
            )
            return

        if not incl_path.exists():
            QMessageBox.warning(
                self,
                "Ошибка",
                "Файл INCL.csv не найден.",
            )
            return

        self.run_button.setEnabled(
            False
        )

        self.open_pdf_button.setEnabled(
            False
        )

        self.open_excel_button.setEnabled(
            False
        )

        self.status_label.setText(
            "Обработка выполняется..."
        )

        parameters = {
            "las_file": las_path,
            "incl_file": incl_path,
            "output_dir": output_path,
            "fonts_dir": self.config.fonts_dir,
            "h1": self.h1_spin.value(),
            "h2": self.h2_spin.value(),
            "data_cols": self.config.data_cols,
            "savgol_window": (
                self.savgol_window_spin.value()
            ),
            "savgol_order": (
                self.savgol_order_spin.value()
            ),
            "binary_window": (
                self.binary_window_spin.value()
            ),
            "binary_offset": (
                self.binary_offset_spin.value()
            ),


            "borehole_diameter": (
                self.config.borehole_diameter
            ),
            "borehole_radius": (
                self.config.borehole_radius
            ),
            "max_amplitude": (
                self.config.max_amplitude
            ),
            "residual_threshold": (
                self.config.residual_threshold
            ),
            "minimum_inliers": (
                self.config.minimum_inliers
            ),
            "minimum_distance": (
                self.config.minimum_sinusoid_distance
            ),
        }

        self.thread = QThread()
        self.worker = ProcessingWorker(
            parameters
        )

        self.worker.moveToThread(
            self.thread
        )

        self.thread.started.connect(
            self.worker.run
        )

        self.worker.finished.connect(
            self.processing_finished
        )

        self.worker.error.connect(
            self.processing_error
        )

        self.worker.finished.connect(
            self.thread.quit
        )

        self.worker.error.connect(
            self.thread.quit
        )

        self.thread.finished.connect(
            self.worker.deleteLater
        )

        self.thread.finished.connect(
            self.thread.deleteLater
        )

        self.thread.finished.connect(self.processing_thread_stopped)
        self.thread.start()

    def processing_thread_stopped(self):
        self.thread = None
        self.worker = None

    def processing_finished(
        self,
        result,
    ):
        self.last_result = result

        self.run_button.setEnabled(
            True
        )

        self.open_pdf_button.setEnabled(
            True
        )

        self.open_excel_button.setEnabled(
            True
        )

        self.status_label.setText(
            "Обработка завершена"
        )

        filtered_image = Path(
            result["filtered_image"]
        )

        result_image = Path(
            result["result_image"]
        )

        self.filtered_viewer.set_image(
            filtered_image
        )

        self.result_viewer.set_data(result["interpretation_payload"])
        self.section_viewer.set_image(
            Path(result["section_image"])
        )
        




        self.fill_results_table(
            result["results"]
        )

        self.info_label.setText(
            "Найдено синусоид: "
            f"{result['sinusoids_count']} | "
            f"PDF: {result['pdf']}"
        )

        QMessageBox.information(
            self,
            "Готово",
            "Обработка успешно завершена.",
        )

    def fill_results_table(self, results):
        self.table.clearContents()

        self.table.setRowCount(
            len(results)
        )

        for row_index, (_, row) in enumerate(
            results.iterrows()
        ):
            values = [
                int(row["id"]),
                f"{row['depth_xm']:.2f}",
                f"{row['amplitude_A']:.2f}",
                f"{row['well_angle']:.2f}",
                f"{row['app_dip']:.2f}",
                f"{row['true_dip']:.2f}",
            ]

            for column_index, value in enumerate(
                values
            ):
                item = QTableWidgetItem(
                    str(value)
                )

                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                self.table.setItem(
                    row_index,
                    column_index,
                    item,
                )

        self.table.resizeColumnsToContents()

    def processing_error(self, message):
        self.run_button.setEnabled(
            True
        )

        self.status_label.setText(
            "Ошибка обработки"
        )

        QMessageBox.critical(
            self,
            "Ошибка",
            message,
        )

    def open_pdf(self):
        if not self.last_result:
            return

        pdf_path = Path(
            self.last_result["pdf"]
        )

        self.open_path(pdf_path)

    def open_excel(self):
        if not self.last_result:
            return

        excel_path = Path(
            self.last_result["excel"]
        )

        self.open_path(excel_path)

    def open_output_folder(self):
        output_path = Path(
            self.output_edit.text()
        )

        output_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.open_path(output_path)

    @staticmethod
    def open_path(path: Path):
        if not path.exists():
            QMessageBox.warning(
                None,
                "Ошибка",
                f"Файл не найден:\n{path}",
            )
            return

        os.startfile(str(path))


def main():
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "imidsh.dip.interpretation"
        )
    except Exception:
        pass

    app = QApplication(sys.argv)

    icon_path = (
        Path(__file__).resolve().parent / "assets" / "icon.png"
    )

    if icon_path.exists():
        app.setWindowIcon(QIcon(str(icon_path)))

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()