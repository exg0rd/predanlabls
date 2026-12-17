"""Isolation Forest по оконным признакам многоканального временного ряда."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


def _extract_features(win: np.ndarray, sensors: list[str],
                      include_ratios: bool = True, eps: float = 1e-3,
                      times: np.ndarray | None = None) -> pd.DataFrame:
    """win: (n_windows, window, n_sensors) -> DataFrame признаков.

    Если переданы times (n_windows, window), slope считается по реальному
    времени (с учётом пропусков секунд), иначе по индексам.
    """
    n_win, w, n_sensors = win.shape
    mean = win.mean(axis=1)
    median = np.median(win, axis=1)
    mn = win.min(axis=1)
    mx = win.max(axis=1)
    std = win.std(axis=1)
    q25, q75 = np.percentile(win, [25, 75], axis=1)
    iqr = q75 - q25
    rms = np.sqrt(np.mean(win ** 2, axis=1))

    if times is None:
        t_rel = np.broadcast_to(np.arange(w, dtype=float), (n_win, w))
    else:
        t_rel = np.asarray(times, dtype=float)
    tc = t_rel - t_rel.mean(axis=1, keepdims=True)
    denom = np.sum(tc ** 2, axis=1)
    denom = np.where(denom > 0, denom, 1.0)
    slope = np.einsum('nwf,nw->nf', win, tc) / denom[:, None]
    delta = win[:, -1, :] - win[:, 0, :]

    blocks = {
        'mean': mean,
        'median': median,
        'min': mn,
        'max': mx,
        'std': std,
        'iqr': iqr,
        'rms': rms,
        'slope': slope,
        'delta': delta,
    }
    out = {}
    for j, sensor in enumerate(sensors):
        for name, arr in blocks.items():
            out[f'{sensor}__{name}'] = arr[:, j]

    if include_ratios:
        idx = {s: i for i, s in enumerate(sensors)}
        flow = 'Volume Flow RateRMS'
        if flow in idx and 'Pressure' in idx:
            out['ratio__flow_pressure'] = (
                mean[:, idx[flow]] / np.maximum(np.abs(mean[:, idx['Pressure']]), eps)
            )
        if flow in idx and 'Current' in idx:
            out['ratio__flow_current'] = (
                mean[:, idx[flow]] / np.maximum(np.abs(mean[:, idx['Current']]), eps)
            )
        if 'Accelerometer1RMS' in idx and 'Accelerometer2RMS' in idx:
            out['ratio__accel_1_2'] = (
                rms[:, idx['Accelerometer1RMS']] /
                np.maximum(rms[:, idx['Accelerometer2RMS']], eps)
            )

    df = pd.DataFrame(out)
    return df.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def window_features(df: pd.DataFrame, sensors: list[str], window: int = 30,
                    step: int = 1, include_ratios: bool = True):
    """Скользящие окна по строкам; метка окна = значение на последней точке окна.

    Возвращает (X_features, end_idx), где end_idx — индексы последних точек окон.
    """
    if window < 2:
        raise ValueError("window должно быть >= 2")
    if step < 1:
        raise ValueError("step должно быть >= 1")
    n = len(df)
    if n < window:
        return pd.DataFrame(columns=[]), np.array([], dtype=int)

    matrix = df[sensors].to_numpy(dtype=float)
    win = sliding_window_view(matrix, window_shape=window, axis=0)
    win = np.transpose(win, (0, 2, 1))  # (n_win_all, window, n_sensors)
    end_all = np.arange(window - 1, n)
    take = np.arange(0, len(end_all), step)
    end_idx = end_all[take]

    # Причинный/физический gap-учёт: не строим окна, пересекающие большие
    # разрывы времени (dt > 2.5 с); для остальных slope считаем по времени.
    if 'elapsed_s' in df.columns:
        t_all = df['elapsed_s'].to_numpy(dtype=float)
        gap_big = np.r_[False, np.diff(t_all) > 2.5]
        gap_win = sliding_window_view(gap_big, window_shape=window, axis=0).copy()
        gap_win[:, 0] = False
        valid = ~gap_win.any(axis=1)
        take = take[valid[take]]
        win = win[take]
        end_idx = end_all[take]
        t_win = sliding_window_view(t_all, window_shape=window, axis=0)[take]
        X = _extract_features(win, sensors, include_ratios=include_ratios, times=t_win)
    else:
        win = win[take]
        X = _extract_features(win, sensors, include_ratios=include_ratios)
    return X, end_idx


def fit_window_iforest(train_normal: pd.DataFrame, sensors: list[str],
                       window: int = 30, step: int = 1,
                       include_ratios: bool = True,
                       n_estimators: int = 200, random_state: int = 42,
                       contamination: str | float = 'auto') -> dict:
    """Fit RobustScaler и IsolationForest строго на окнах train_normal."""
    X, end_idx = window_features(
        train_normal, sensors, window=window, step=step,
        include_ratios=include_ratios,
    )
    if len(X) == 0:
        raise ValueError("train_normal короче одного окна")
    scaler = RobustScaler().fit(X)
    X_scaled = scaler.transform(X)
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    ).fit(X_scaled)
    return {
        'scaler': scaler,
        'model': model,
        'feature_names': list(X.columns),
        'sensors': list(sensors),
        'window': int(window),
        'step': int(step),
        'include_ratios': bool(include_ratios),
        'train_end_idx': end_idx,
    }


def score_window_iforest(df: pd.DataFrame, bundle: dict) -> dict:
    """Anomaly score окон (больше = аномальнее) и полный вектор по строкам df.

    score_full содержит -inf для первых window-1 позиций, где полного окна нет.
    """
    sensors = bundle['sensors']
    X, end_idx = window_features(
        df, sensors,
        window=bundle['window'], step=bundle['step'],
        include_ratios=bundle['include_ratios'],
    )
    if len(X) == 0:
        return {
            'end_idx': end_idx,
            'score_window': np.array([], dtype=float),
            'score_full': np.full(len(df), -np.inf, dtype=float),
            'features': X,
        }
    X = X.reindex(columns=bundle['feature_names'], fill_value=0.0)
    X_scaled = bundle['scaler'].transform(X)
    # decision_function: меньше = аномальнее, поэтому берём минус
    score_window = -bundle['model'].decision_function(X_scaled)
    score_full = np.full(len(df), -np.inf, dtype=float)
    score_full[end_idx] = score_window
    return {
        'end_idx': end_idx,
        'score_window': score_window,
        'score_full': score_full,
        'features': X,
    }
