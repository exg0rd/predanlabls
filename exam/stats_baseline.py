"""Быстрый baseline обнаружения аномалий: первые разности + робастная MAD-статистика."""
from __future__ import annotations

import numpy as np
import pandas as pd

MAD_TO_SIGMA = 1.4826


def _time_deltas(df: pd.DataFrame, max_dt: float = 1.5) -> np.ndarray:
    """Δt между соседними строками в секундах (1.0 для первой строки)."""
    n = len(df)
    if n == 0:
        return np.array([], dtype=float)
    if 'elapsed_s' in df.columns:
        t = df['elapsed_s'].to_numpy(dtype=float)
        dt = np.diff(t, prepend=t[0] - 1.0)
    elif 'datetime' in df.columns:
        t = pd.to_datetime(df['datetime'])
        dt = np.r_[1.0, (t.iloc[1:].to_numpy() - t.iloc[:-1].to_numpy()) / np.timedelta64(1, 's')].astype(float)
    else:
        dt = np.ones(n, dtype=float)
    return dt


def first_differences(df: pd.DataFrame, sensors: list[str],
                      max_dt: float = 1.5) -> pd.DataFrame:
    """Δx_t = x_t - x_{t-1} по каждому сенсору, gap-aware.

    На больших разрывах времени (dt > max_dt) разность обнуляется, чтобы
    пропущенные секунды не создавали искусственные всплески.
    """
    d = df[sensors].astype(float).diff()
    arr = d.to_numpy(dtype=float, copy=True)
    if len(arr) > 0:
        arr[0, :] = 0.0
        gap = _time_deltas(df, max_dt=max_dt) > max_dt
        gap[0] = False
        arr[gap, :] = 0.0
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return pd.DataFrame(arr, columns=sensors, index=df.index)


def fit_diff_mad(df_normal: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Медиана и MAD первых разностей, строго на train_normal."""
    d = first_differences(df_normal, sensors)
    median = d.median()
    mad = (d - median).abs().median()
    scale = MAD_TO_SIGMA * mad
    std_fallback = d.std(ddof=0)
    scale = scale.where(scale > 0, std_fallback.where(std_fallback > 0, 1.0))
    return pd.DataFrame({
        'median': median,
        'mad': mad,
        'scale': scale,
    }).rename_axis('sensor')


def diff_mad_scores(df: pd.DataFrame, params: pd.DataFrame,
                    sensors: list[str], agg: str = 'max') -> np.ndarray:
    """Робастные Z первых разностей и их агрегация по сенсорам.

    z_t,s = (Δx_t,s - median_s) / (1.4826 * MAD_s)
    agg='max': max_s |z_t,s|
    agg='l2' : sqrt(sum_s z_t,s^2)
    """
    if agg not in ('max', 'l2'):
        raise ValueError("agg должен быть 'max' или 'l2'")
    d = first_differences(df, sensors)
    med = params.loc[sensors, 'median'].to_numpy(dtype=float)
    scale = params.loc[sensors, 'scale'].to_numpy(dtype=float)
    z = (d.to_numpy(dtype=float) - med) / scale
    if agg == 'max':
        return np.max(np.abs(z), axis=1)
    return np.sqrt(np.sum(z ** 2, axis=1))
