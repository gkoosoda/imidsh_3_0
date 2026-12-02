import numpy as np
import pandas as pd


def compute_statistics(frame, columns, null_value=-999.25):
    depth = pd.to_numeric(frame["DEPT"], errors="coerce").to_numpy(float)
    if not len(depth) or not np.isfinite(depth).all():
        raise ValueError("Пустая или некорректная шкала глубины")
    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce").astype(float)
    a = values.to_numpy()
    missing = ~np.isfinite(a)
    if np.isfinite(null_value):
        missing |= np.isclose(a, null_value, rtol=0, atol=0.01)
    values = values.mask(missing)
    rows = []
    for col in columns:
        s = values[col].dropna()
        mask = values[col].isna().to_numpy()
        run = longest = 0
        for flag in mask:
            run = run + 1 if flag else 0
            longest = max(longest, run)
        q = s.quantile([.05, .25, .5, .75, .95])
        iqr = q.loc[.75] - q.loc[.25]
        out = int(((s < q.loc[.25] - 1.5 * iqr) | (s > q.loc[.75] + 1.5 * iqr)).sum())
        rows.append({"Сектор": col, "Всего отсчётов": len(values), "Валидных": len(s),
                     "Пропуски, отсч.": int(mask.sum()), "Пропуски, %": 100 * mask.mean(),
                     "Макс. пропуск, отсч.": longest,
                     "Среднее": s.mean(), "Медиана": s.median(), "СКО": s.std(ddof=1),
                     "Минимум": s.min(), "P05": q.loc[.05], "P25": q.loc[.25],
                     "P75": q.loc[.75], "P95": q.loc[.95], "Максимум": s.max(),
                     "MAD": (s - s.median()).abs().median(),
                     "За 1.5 IQR, %": 100 * out / len(s) if len(s) else np.nan})
    steps = np.diff(depth)
    positive = steps[steps > 0]
    typical = float(np.median(positive)) if len(positive) else np.nan
    notes = []
    if np.any(steps == 0): notes.append("Есть повторяющиеся глубины.")
    if np.any(steps < 0): notes.append("Шкала глубины немонотонна.")
    if len(positive) and not np.allclose(positive, typical, rtol=.01, atol=1e-8):
        notes.append("Шаг глубины неравномерный.")
    return {"depth": depth, "values": values, "table": pd.DataFrame(rows),
            "step": typical, "duplicates": int((steps == 0).sum()), "notes": notes}
