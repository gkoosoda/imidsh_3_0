from pathlib import Path
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QPushButton,
                              QTabWidget, QTableWidget, QTableWidgetItem,
                              QFileDialog, QMessageBox)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from statistics_core import compute_statistics
from io_data import load_las_data, get_null_value


class StatisticsLoader(QThread):
    ready = Signal(dict)
    failed = Signal(str)

    def __init__(self, filename, h1, h2, columns, parent=None):
        super().__init__(parent)
        self.args = (filename, h1, h2, columns)

    def run(self):
        try:
            las, frame = load_las_data(*self.args)
            data = compute_statistics(frame, self.args[3], get_null_value(las))
            data["units"] = {c: str(las.curves[c].unit or "не указана") for c in self.args[3]}
            data["filename"] = str(self.args[0])
            self.ready.emit(data)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class StatisticsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.loader = None
        self.data = None
        self.export_table = None
        layout = QVBoxLayout(self)
        self.summary = QLabel("Выберите LAS и интервал, затем нажмите «Загрузить статистику».")
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.export_button = QPushButton("Экспорт статистики CSV")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_csv)
        layout.addWidget(self.export_button)
        self.pages = QTabWidget()
        layout.addWidget(self.pages)
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.pages.addTab(self.table, "По секторам")
        page = QWidget()
        graph_layout = QVBoxLayout(page)
        self.figure = Figure(figsize=(8, 6), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        graph_layout.addWidget(NavigationToolbar2QT(self.canvas, page))
        graph_layout.addWidget(self.canvas)
        self.pages.addTab(page, "Распределения")
        self.notes = QLabel()
        self.notes.setWordWrap(True)
        layout.addWidget(self.notes)

    def load_data(self, filename, h1, h2, columns):
        if self.loader is not None:
            QMessageBox.information(self, "Статистика", "Дождитесь завершения загрузки.")
            return
        if h2 <= h1:
            QMessageBox.warning(self, "Статистика", "Конечная глубина должна быть больше начальной.")
            return
        self.data = None
        self.export_table = None
        self.table.setRowCount(0)
        self.figure.clear()
        self.canvas.draw_idle()
        self.notes.clear()
        self.export_button.setEnabled(False)
        self.summary.setText("Загрузка исходных данных…")
        self.loader = StatisticsLoader(Path(filename), h1, h2, columns, self)
        self.loader.ready.connect(self.show_data)
        self.loader.failed.connect(self.show_error)
        self.loader.finished.connect(self.release_loader)
        self.loader.start()

    def release_loader(self):
        loader = self.loader
        self.loader = None
        if loader is not None:
            loader.deleteLater()

    def show_error(self, message):
        self.summary.setText("Не удалось загрузить статистику.")
        QMessageBox.warning(self, "Статистика", message)

    def show_data(self, data):
        try:
            self.render_data(data)
        except Exception as exc:
            self.show_error(f"Ошибка отображения статистики: {exc}")

    def render_data(self, data):
        values, depth = data["values"], data["depth"]
        columns = list(values.columns)
        units = data["units"]
        pct = 100 * values.isna().to_numpy().mean()
        self.summary.setText(
            f"Источник: {data['filename']}\n"
            f"MD: {depth.min():.3f}–{depth.max():.3f} м | "
            f"Отсчётов: {len(depth)} | Секторов: {len(columns)} | "
            f"Медианный положительный шаг: {data['step']:.5g} м | "
            f"Пропуски: {pct:.2f}% | Дубли глубины: {data['duplicates']}")
        table = data["table"].copy()
        table.insert(1, "Единица LAS", [units[c] for c in columns])
        self.table.setRowCount(len(table))
        self.table.setColumnCount(len(table.columns))
        self.table.setHorizontalHeaderLabels(list(table.columns))
        for i, row in enumerate(table.itertuples(index=False, name=None)):
            for j, value in enumerate(row):
                if isinstance(value, (float, np.floating)):
                    text = f"{value:.5g}" if np.isfinite(value) else "—"
                else:
                    text = str(value)
                self.table.setItem(i, j, QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.figure.clear()
        axes = self.figure.subplots(max(1, (len(columns) + 1) // 2), 2, squeeze=False)
        for ax, col in zip(axes.flat, columns):
            arr = values[col].dropna().to_numpy()
            if len(arr):
                ax.hist(arr, bins=min(40, max(1, int(np.sqrt(len(arr))))),
                        color="steelblue", alpha=.85)
                ax.axvline(np.mean(arr), color="darkorange", linestyle="--", label="Среднее")
                ax.axvline(np.median(arr), color="darkred", linestyle=":", label="Медиана")
                ax.legend(fontsize=8)
            else:
                ax.text(.5, .5, "Нет валидных данных", ha="center", transform=ax.transAxes)
            ax.set_title(f"{col}: n={len(arr)}")
            ax.set_xlabel(units[col])
            ax.set_ylabel("Число отсчётов")
            ax.grid(axis="y", alpha=.2)
        for ax in list(axes.flat)[len(columns):]:
            ax.set_visible(False)
        self.canvas.draw_idle()
        self.notes.setText("\n".join(data["notes"]))
        self.data = data
        self.export_table = table
        self.export_button.setEnabled(True)

    def export_csv(self):
        if self.export_table is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Сохранить статистику", "sector_statistics.csv", "CSV (*.csv)")
        if not filename:
            return
        try:
            self.export_table.to_csv(filename, index=False, sep=";", encoding="utf-8-sig")
        except Exception as exc:
            QMessageBox.warning(self, "Экспорт", str(exc))
