import numpy as np


def depth_edges(depth):
    d = np.asarray(depth, dtype=float)
    if d.ndim != 1 or len(d) < 2 or not np.isfinite(d).all() or np.any(np.diff(d) <= 0):
        raise ValueError("Для планшета нужны минимум две строго возрастающие глубины без дублей.")
    middle = (d[:-1] + d[1:]) / 2
    return np.r_[d[0] - (d[1]-d[0])/2, middle, d[-1] + (d[-1]-d[-2])/2]


def curve_depth(parameters, sectors, depth):
    amplitude, phase, center = parameters
    theta = np.linspace(-.5, sectors-.5, 300)
    pixels = center + amplitude * np.sin(theta / 8.0 * 2*np.pi - phase)
    d = np.asarray(depth, dtype=float)
    md = np.interp(pixels, np.arange(len(d)), d, left=np.nan, right=np.nan)
    return theta, md
