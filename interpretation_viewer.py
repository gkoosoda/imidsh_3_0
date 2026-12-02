import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox, QScrollBar
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

VISIBLE_DEPTH_M = 40.0
SCROLL_STEPS = 100000


def depth_edges(depth):
    d = np.asarray(depth, dtype=float)
    if d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all() or np.any(np.diff(d) <= 0):
        raise ValueError("Нужны минимум две строго возрастающие глубины без дублей.")
    return np.r_[d[0]-(d[1]-d[0])/2, (d[:-1]+d[1:])/2, d[-1]+(d[-1]-d[-2])/2]


def curve_depth(parameters, sectors, depth):
    amplitude, phase, center = parameters
    sector = np.linspace(-.5, sectors-.5, 300)
    pixels = center + amplitude*np.sin(sector/8.0*2*np.pi-phase)
    d = np.asarray(depth, dtype=float)
    return sector, np.interp(pixels, np.arange(len(d)), d, left=np.nan, right=np.nan)


def scroll_window(dmin, dmax, span, value):
    span = min(max(float(span), 1e-9), dmax-dmin)
    top = dmin + max(0., dmax-dmin-span)*np.clip(value/SCROLL_STEPS, 0, 1)
    return float(top+span), float(top)


class TabletToolbar(NavigationToolbar2QT):
    def home(self, *args):
        self.parent().reset_view()


class ImageInterpretationViewer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.payload = None
        self.lines, self.points, self.angle_labels = [], [], []
        self.selected_line = None
        self._syncing = False
        layout = QVBoxLayout(self)
        options = QHBoxLayout()
        self.show_lines = QCheckBox("Синусоиды")
        self.show_lines.setChecked(True)
        self.show_lines.toggled.connect(self.toggle_lines)
        options.addWidget(self.show_lines)
        options.addStretch()
        self.range_label = QLabel("Прокрутка: колесо мыши или полоса справа")
        options.addWidget(self.range_label)
        layout.addLayout(options)
        self.figure = Figure(figsize=(12, 8), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = TabletToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        row = QHBoxLayout()
        row.addWidget(self.canvas, 1)
        self.scrollbar = QScrollBar(Qt.Orientation.Vertical)
        self.scrollbar.setRange(0, 0)
        self.scrollbar.setToolTip("Прокрутка всех треков по глубине")
        self.scrollbar.valueChanged.connect(self.scrollbar_changed)
        row.addWidget(self.scrollbar)
        layout.addLayout(row, 1)
        self.info = QLabel("Выполните обработку. Значения углов появятся рядом с точками.")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.canvas.mpl_connect("scroll_event", self.wheel_scroll)
        self.canvas.mpl_connect("pick_event", self.pick_event)

    def set_data(self, payload):
        depth = np.asarray(payload["depth"], float)
        edges = depth_edges(depth)
        n = np.asarray(payload["binary"]).shape[0]
        if n != 8:
            raise ValueError("Текущая синусоидальная модель рассчитана на 8 секторов.")
        for name in ("raw", "filtered", "binary"):
            if np.asarray(payload[name]).shape != (n, len(depth)):
                raise ValueError(f"Несогласованный размер массива {name}.")
        self.payload = payload
        self.depth = depth
        self.dmin, self.dmax = float(depth[0]), float(depth[-1])
        self.lines, self.points, self.angle_labels = [], [], []
        self.selected_line = None
        self.figure.clear()
        self.axes = self.figure.subplots(
            1, 4, sharey=True,
            gridspec_kw={"width_ratios": [1, 1, 1, 1.5]},
        )
        # Масштаб секторов общий только у имиджей; углы имеют свою ось X.
        self.axes[1].sharex(self.axes[0])
        self.axes[2].sharex(self.axes[0])
        raw = np.asarray(payload["raw"], float)
        valid = raw[np.isfinite(raw)]
        limits = np.percentile(valid, [2, 98]) if len(valid) else (0, 1)
        if limits[0] == limits[1]:
            limits = (limits[0]-.5, limits[1]+.5)
        self.image_norm = Normalize(vmin=limits[0], vmax=limits[1])
        self.meshes = []
        for ax, key, title in zip(
                self.axes[:3], ["raw", "filtered", "binary"],
                ["Исходный имидж", "После фильтрации", "Маска и границы"]):
            data = np.ma.masked_invalid(np.asarray(payload[key], float).T)
            kwargs = ({"cmap": ListedColormap(["#eeeeee", "#686868"]), "vmin": 0, "vmax": 1}
                      if key == "binary" else {"cmap": "viridis", "norm": self.image_norm})
            mesh = ax.pcolormesh(np.arange(n+1)-.5, edges, data,
                                 shading="flat", rasterized=True, **kwargs)
            self.meshes.append(mesh)
            ax.set_title(title, fontsize=10)
            ax.set_xlim(-.5, n-.5)
            ax.set_xticks(range(n))
            ax.set_xlabel("Сектор (индекс)")
            ax.set_aspect("auto")
        self.axes[0].set_ylabel("MD, м")
        for model in payload["models"]:
            sectors, md = curve_depth(model, n, depth)
            line, = self.axes[2].plot(sectors, md, color="#08a9ff", lw=.9,
                                      visible=self.show_lines.isChecked())
            self.lines.append(line)
        ax = self.axes[3]
        ax.set_title("Расчётные углы", fontsize=10)
        ax.set_xlabel("Угол из true_dip, °")
        ax.axvline(0, color="gray", lw=.8)
        ax.grid(alpha=.25)
        finite_angles = []
        for i, (_, record) in enumerate(payload["results"].iterrows()):
            angle, md = float(record["true_dip"]), float(record["depth_xm"])
            if not np.isfinite(angle) or not np.isfinite(md):
                continue
            finite_angles.append(angle)
            point, = ax.plot([angle], [md], "o", ms=4.5, color="#0066aa", picker=6)
            self.points.append((point, i, record))
            label = ax.annotate(
                f"{angle:+.2f}°", xy=(angle, md), xytext=(7, 0),
                textcoords="offset points", va="center", ha="left",
                fontsize=9, color="#17334d", annotation_clip=True,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": .7})
            self.angle_labels.append((label, md))
        if finite_angles:
            lo, hi = min(0., min(finite_angles)), max(0., max(finite_angles))
            width = max(hi-lo, 10.)
            ax.set_xlim(lo-.12*width, hi+.45*width)
        else:
            ax.set_xlim(-10, 10)
        for axis in self.axes:
            axis.callbacks.connect("ylim_changed", self.ylim_changed)
        self.reset_view()
        self.toolbar.update()
        self.info.setText(
            f"Событий: {len(payload['results'])}. Окно при открытии: до {VISIBLE_DEPTH_M:g} м. "
            "Колесо и полоса справа прокручивают все треки. "
            "Масштаб глубины и секторов у имиджей общий; цветовая шкала до/после общая. "
            "Значения углов подписаны. Расчёт углов не изменён.")

    def reset_view(self):
        if self.payload is None:
            return
        span = min(VISIBLE_DEPTH_M, self.dmax-self.dmin)
        self.axes[0].set_ylim(self.dmin+span, self.dmin)
        self.axes[0].set_xlim(-.5, 7.5)
        self.sync_scrollbar()
        self.canvas.draw_idle()

    def sync_scrollbar(self):
        if self.payload is None or self._syncing:
            return
        self._syncing = True
        try:
            bottom, top = self.axes[0].get_ylim()
            top, bottom = min(top, bottom), max(top, bottom)
            span = bottom-top
            travel = max(0., self.dmax-self.dmin-span)
            self.scrollbar.blockSignals(True)
            try:
                if travel <= 1e-8:
                    self.scrollbar.setRange(0, 0)
                else:
                    self.scrollbar.setRange(0, SCROLL_STEPS)
                    self.scrollbar.setPageStep(max(1, min(SCROLL_STEPS, round(span/travel*SCROLL_STEPS))))
                    self.scrollbar.setSingleStep(max(1, min(SCROLL_STEPS, round(.12*span/travel*SCROLL_STEPS))))
                    self.scrollbar.setValue(round(np.clip((top-self.dmin)/travel, 0, 1)*SCROLL_STEPS))
            finally:
                self.scrollbar.blockSignals(False)
            self.range_label.setText(f"MD {top:.2f}–{bottom:.2f} м")
            for label, md in self.angle_labels:
                label.set_visible(top <= md <= bottom)
        finally:
            self._syncing = False

    def ylim_changed(self, axis):
        self.sync_scrollbar()

    def scrollbar_changed(self, value):
        if self.payload is None or self._syncing:
            return
        bottom, top = self.axes[0].get_ylim()
        self.axes[0].set_ylim(*scroll_window(self.dmin, self.dmax, abs(bottom-top), value))
        self.canvas.draw_idle()

    def wheel_scroll(self, event):
        if self.payload is None:
            return
        bottom, top = self.axes[0].get_ylim()
        span = abs(bottom-top)
        if self.dmax-self.dmin-span <= 1e-8:
            return
        steps = float(getattr(event, "step", 0))
        if steps == 0:
            steps = 1 if event.button == "up" else -1
        new_top = np.clip(min(top, bottom)-steps*.12*span, self.dmin, self.dmax-span)
        self.axes[0].set_ylim(new_top+span, new_top)
        self.canvas.draw_idle()

    def toggle_lines(self, checked):
        for line in self.lines:
            line.set_visible(checked)
        self.canvas.draw_idle()

    def pick_event(self, event):
        for artist, i, row in self.points:
            if event.artist is not artist:
                continue
            if self.selected_line is not None:
                self.selected_line.set_color("#08a9ff")
                self.selected_line.set_linewidth(.9)
            if i < len(self.lines):
                self.selected_line = self.lines[i]
                self.selected_line.set_color("#ff9900")
                self.selected_line.set_linewidth(2)
            self.info.setText(
                f"№{int(row['id'])}; MD {float(row['depth_xm']):.2f} м; "
                f"угол {float(row['true_dip']):+.2f}°. "
                "Значение взято из существующего расчёта.")
            self.canvas.draw_idle()
            break
