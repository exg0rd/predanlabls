"""Автоэнкодер по оконным признакам (MLP reconstruction error)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

import window_iforest as wi


def fit_window_autoencoder(train_normal: pd.DataFrame, sensors: list[str],
                           window: int = 30, step: int = 1,
                           include_ratios: bool = True,
                           hidden: tuple[int, ...] = (32, 16, 32),
                           max_iter: int = 100,
                           random_state: int = 42) -> dict:
    X, end_idx = wi.window_features(
        train_normal, sensors, window=window, step=step,
        include_ratios=include_ratios,
    )
    if len(X) == 0:
        raise ValueError("train_normal короче одного окна")
    scaler = RobustScaler().fit(X)
    X_scaled = scaler.transform(X)
    model = MLPRegressor(
        hidden_layer_sizes=hidden,
        activation='relu',
        solver='adam',
        alpha=1e-4,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        random_state=random_state,
    ).fit(X_scaled, X_scaled)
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


def score_window_autoencoder(df: pd.DataFrame, bundle: dict,
                             error: str = 'huber') -> dict:
    """Reconstruction anomaly score.

    error='huber' (по умолчанию): Huber-ошибка по признакам (delta=1)
    для устойчивости к тяжёлому хвосту одиночных признаков.
    error='mse' / 'mae' — средние квадратичная / абсолютная ошибки.
    """
    X, end_idx = wi.window_features(
        df, bundle['sensors'],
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
    recon = bundle['model'].predict(X_scaled)
    resid = X_scaled - recon
    abs_r = np.abs(resid)
    if error == 'huber':
        delta = 1.0
        per_feat = np.where(abs_r <= delta, 0.5 * resid ** 2,
                            delta * (abs_r - 0.5 * delta))
        score_window = per_feat.mean(axis=1)
    elif error == 'mae':
        score_window = abs_r.mean(axis=1)
    elif error == 'mse':
        score_window = np.mean(resid ** 2, axis=1)
    else:
        raise ValueError("error должен быть 'huber', 'mae' или 'mse'")
    score_full = np.full(len(df), -np.inf, dtype=float)
    score_full[end_idx] = score_window
    return {
        'end_idx': end_idx,
        'score_window': score_window,
        'score_full': score_full,
        'features': X,
    }
