"""Нормировка, объединение и сглаживание anomaly score."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _robust_center_scale(s: np.ndarray) -> tuple[float, float]:
    med = float(np.median(s))
    q25, q75 = np.percentile(s, [25, 75])
    scale = float(q75 - q25)
    if not np.isfinite(scale) or scale <= 0:
        mad = 1.4826 * np.median(np.abs(s - med))
        scale = float(mad) if mad > 0 else 1.0
    return med, scale


def fit_score_normalizer(val_normal_scores, method: str = 'log_robust') -> dict:
    """Обучить нормировку score строго на val_normal.

    method='log_robust': robust z + signed log1p + повторный robust-скейлинг.
    Монотонный и неограниченный сверху трансформ без клиппинга/тай-групп.
    method='quantile': эмпирический CDF в [0, 1].
    method='robust': обычный robust z без логарифма.
    """
    s = np.asarray(val_normal_scores, dtype=float).ravel()
    s = s[np.isfinite(s)]
    if len(s) == 0:
        raise ValueError("пустой val_normal_scores")
    if method == 'quantile':
        return {'method': 'quantile', 'reference_sorted': np.sort(s)}
    if method == 'robust':
        med, scale = _robust_center_scale(s)
        return {'method': 'robust', 'median': med, 'scale': scale}
    if method == 'log_robust':
        med, scale = _robust_center_scale(s)
        z = (s - med) / scale
        logz = np.sign(z) * np.log1p(np.abs(z))
        out_med, out_scale = _robust_center_scale(logz)
        return {
            'method': 'log_robust',
            'median': med,
            'scale': scale,
            'out_median': out_med,
            'out_scale': out_scale,
        }
    raise ValueError("method должен быть 'log_robust', 'robust' или 'quantile'")


def transform_score_normalizer(scores, normalizer: dict) -> np.ndarray:
    """Привести score к единой шкале; невалидные/недоступные позиции -> 0."""
    s = np.asarray(scores, dtype=float).ravel()
    out = np.zeros(len(s), dtype=float)
    finite = np.isfinite(s)
    method = normalizer['method']
    if method == 'quantile':
        ref = normalizer['reference_sorted']
        out[finite] = np.searchsorted(ref, s[finite], side='right') / len(ref)
    elif method == 'robust':
        out[finite] = (s[finite] - normalizer['median']) / normalizer['scale']
    elif method == 'log_robust':
        z = (s[finite] - normalizer['median']) / normalizer['scale']
        logz = np.sign(z) * np.log1p(np.abs(z))
        out[finite] = (logz - normalizer['out_median']) / normalizer['out_scale']
    else:
        raise ValueError("неизвестный тип normalizer")
    return out


def combine_normalized_scores(components: dict[str, np.ndarray],
                              weights: dict[str, float] | None = None,
                              mode: str = 'weighted') -> np.ndarray:
    """Объединить нормированные скоры: 'weighted' или 'max'."""
    keys = list(components.keys())
    stack = np.vstack([np.asarray(components[k], dtype=float) for k in keys])
    if weights is None:
        weights = {k: 1.0 for k in keys}
    w = np.array([float(weights[k]) for k in keys], dtype=float)
    if mode == 'weighted':
        if np.sum(w) == 0:
            raise ValueError("сумма весов должна быть > 0")
        return np.average(stack, axis=0, weights=w)
    if mode == 'max':
        return np.max(stack * w[:, None], axis=0)
    raise ValueError("mode должен быть 'weighted' или 'max'")


def median_filter_scores(score, window: int = 5, causal: bool = True) -> np.ndarray:
    """Медианное сглаживание по времени (окно 3-5 секунд).

    causal=True (по умолчанию): trailing-окно [t-window+1, t], без заглядывания
    в будущее — корректно для online-постановки и расчёта задержки.
    causal=False: центрированное окно (только для офлайн-анализа).
    """
    if window < 1:
        raise ValueError("window должно быть >= 1")
    s = pd.Series(np.asarray(score, dtype=float))
    return s.rolling(window=window, center=not causal,
                     min_periods=1).median().to_numpy()
