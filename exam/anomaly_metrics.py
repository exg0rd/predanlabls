"""Метрики бинарного обнаружения аномалий: PR-AUC, F1 и прикладные event/changepoint-метрики.

Стандартные метрики считаются через sklearn.metrics (average_precision_score,
precision_score, recall_score, f1_score, confusion_matrix,
precision_recall_curve). Самостоятельно реализованы только прикладные
метрики без готовых аналогов в sklearn: event-wise recall/delay, bounded
event recall, changepoint matching с допуском и калибровка под FA/hour.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score as sklearn_f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def _as_binary(y) -> np.ndarray:
    y = np.asarray(y).ravel()
    if y.dtype == bool:
        return y.astype(np.int8)
    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("y_true должно содержать только 0/1")
    return y.astype(np.int8)


def precision_recall_f1(y_true, y_pred) -> dict[str, float]:
    y_true = _as_binary(y_true)
    y_pred = _as_binary(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true и y_pred разной длины")

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = sklearn_f1_score(y_true, y_pred, zero_division=0)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def f1_score(y_true, y_pred) -> float:
    return precision_recall_f1(y_true, y_pred)["f1"]


def pr_auc(y_true, y_score) -> float:
    """PR-AUC (Average Precision) через sklearn.metrics.average_precision_score."""
    y_true = _as_binary(y_true)
    y_score = np.asarray(y_score, dtype=float).ravel()
    if y_true.shape != y_score.shape:
        raise ValueError("y_true и y_score разной длины")
    if not np.all(np.isfinite(y_score)):
        raise ValueError("y_score содержит NaN/inf")
    if y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def evaluate_scores(y_true, y_score, threshold: float) -> dict[str, float]:
    """Полный набор метрик при правиле anomaly = (score >= threshold)."""
    y_true = _as_binary(y_true)
    y_score = np.asarray(y_score, dtype=float).ravel()
    y_pred = (y_score >= threshold).astype(np.int8)
    out = precision_recall_f1(y_true, y_pred)
    out["pr_auc"] = pr_auc(y_true, y_score)
    out["threshold"] = float(threshold)
    return out


def threshold_for_fpr(y_neg_score, target_fpr: float = 0.01) -> float:
    """Порог по нормальным score из val_normal: доля ложных тревог <= target_fpr."""
    y_neg_score = np.asarray(y_neg_score, dtype=float).ravel()
    y_neg_score = y_neg_score[np.isfinite(y_neg_score)]
    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr должен быть в [0, 1]")
    if len(y_neg_score) == 0:
        raise ValueError("пустой массив нормальных score")
    return float(np.quantile(y_neg_score, 1.0 - target_fpr, method="higher"))


def best_threshold_by_f1(y_true, y_score) -> tuple[float, float]:
    """Порог, максимизирующий F1 на размеченной выборке (для val_anom).

    Использует sklearn.metrics.precision_recall_curve.
    """
    y_true = _as_binary(y_true)
    y_score = np.asarray(y_score, dtype=float).ravel()
    if y_true.shape != y_score.shape:
        raise ValueError("y_true и y_score разной длины")
    if y_true.sum() == 0:
        return float("nan"), 0.0
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision, dtype=float),
        where=(precision + recall) > 0,
    )
    # precision_recall_curve возвращает thresholds на 1 короче precision/recall
    best_idx = int(np.argmax(f1[:-1])) if len(thresholds) > 0 else 0
    if len(thresholds) == 0:
        return float("nan"), 0.0
    return float(thresholds[best_idx]), float(f1[best_idx])


def find_anomaly_episodes(y_true) -> list[tuple[int, int]]:
    """Непрерывные интервалы y_true==1 как список (start_idx, end_idx) включительно."""
    y = _as_binary(y_true)
    if len(y) == 0:
        return []
    starts = np.flatnonzero((y == 1) & (np.r_[0, y[:-1]] == 0))
    ends = np.flatnonzero((y == 1) & (np.r_[y[1:], 0] == 0))
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def event_wise_detection(y_true, y_pred, timestamps_s=None, episodes=None) -> dict:
    """Event-wise Recall и средняя задержка обнаружения.

    Инцидент (эпизод) считается пойманным, если внутри интервала аномалии
    [start_idx, end_idx] есть хотя бы один y_pred==1. Задержка для пойманного
    эпизода — время от start_idx до первого срабатывания внутри эпизода.
    Средняя задержка считается по пойманным эпизодам; пропущенные эпизоды
    учитываются в event_recall, а не в среднем delay.
    """
    y_true = _as_binary(y_true)
    y_pred = _as_binary(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true и y_pred разной длины")

    if episodes is None:
        episodes = find_anomaly_episodes(y_true)
    else:
        episodes = [(int(s), int(e)) for s, e in episodes]

    if timestamps_s is None:
        t = np.arange(len(y_true), dtype=float)
    else:
        t = np.asarray(timestamps_s, dtype=float).ravel()
        if t.shape != y_true.shape:
            raise ValueError("timestamps_s должен совпадать по длине с y_true")

    events = []
    delays = []
    for s, e in episodes:
        alarms = np.flatnonzero(y_pred[s:e + 1] == 1)
        if len(alarms) > 0:
            first = s + int(alarms[0])
            delay = float(t[first] - t[s])
            detected = True
            delays.append(delay)
        else:
            first = None
            delay = float("nan")
            detected = False
        events.append({
            'start_idx': s,
            'end_idx': e,
            'detected': detected,
            'first_alarm_idx': first,
            'delay_s': delay,
            'delay_points': (first - s) if first is not None else None,
        })

    n_events = len(episodes)
    n_detected = len(delays)
    return {
        'event_recall': float(n_detected / n_events) if n_events > 0 else float('nan'),
        'mean_detection_delay_s': float(np.mean(delays)) if delays else float('nan'),
        'n_events': n_events,
        'n_detected': n_detected,
        'events': events,
    }


def event_wise_recall(y_true, y_pred, episodes=None) -> float:
    return event_wise_detection(y_true, y_pred, episodes=episodes)['event_recall']


def mean_detection_delay(y_true, y_pred, timestamps_s=None, episodes=None) -> float:
    return event_wise_detection(y_true, y_pred, timestamps_s=timestamps_s,
                                episodes=episodes)['mean_detection_delay_s']


def event_wise_metrics_from_scores(y_true, y_score, threshold, timestamps_s=None,
                                   episodes=None) -> dict:
    y_score = np.asarray(y_score, dtype=float).ravel()
    y_pred = (y_score >= threshold).astype(np.int8)
    return event_wise_detection(y_true, y_pred, timestamps_s=timestamps_s,
                                episodes=episodes)


def evaluate_changepoints(true_idx, pred_idx, timestamps_s=None,
                          tolerance_s: float = 15.0) -> dict:
    """Оценка обнаружения changepoint с допуском по времени ±tolerance_s.

    Сопоставление one-to-one: сначала рассматриваются все пары (true, pred)
    в пределах допуска, затем они жадно выбираются по возрастанию |Δt|.
    Возвращает TP/FP/FN, precision, recall, F1 и ошибки по времени.
    """
    true_idx = np.unique(np.asarray(true_idx, dtype=int).ravel())
    pred_idx = np.unique(np.asarray(pred_idx, dtype=int).ravel())
    if tolerance_s < 0:
        raise ValueError("tolerance_s должно быть >= 0")

    if timestamps_s is None:
        n = max([0, int(true_idx.max()) if len(true_idx) else 0,
                 int(pred_idx.max()) if len(pred_idx) else 0]) + 1
        t = np.arange(n, dtype=float)
    else:
        t = np.asarray(timestamps_s, dtype=float).ravel()

    def idx_to_time(idx):
        if len(idx) == 0:
            return np.array([], dtype=float)
        if idx.min() < 0 or idx.max() >= len(t):
            raise ValueError("индекс changepoint вне диапазона timestamps_s")
        return t[idx]

    true_t = idx_to_time(true_idx)
    pred_t = idx_to_time(pred_idx)

    candidate_pairs = []
    for i, tt in enumerate(true_t):
        for j, pt in enumerate(pred_t):
            err = pt - tt
            if abs(err) <= tolerance_s:
                candidate_pairs.append((abs(err), i, j, err))
    candidate_pairs.sort(key=lambda x: (x[0], x[1], x[2]))

    matched_true, matched_pred = set(), set()
    matches = []
    for abs_err, i, j, err in candidate_pairs:
        if i in matched_true or j in matched_pred:
            continue
        matched_true.add(i)
        matched_pred.add(j)
        matches.append({
            'true_idx': int(true_idx[i]),
            'pred_idx': int(pred_idx[j]),
            'true_time_s': float(true_t[i]),
            'pred_time_s': float(pred_t[j]),
            'error_s': float(err),
            'abs_error_s': float(abs_err),
        })

    tp = len(matches)
    fp = int(len(pred_idx) - tp)
    fn = int(len(true_idx) - tp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    abs_errors = [m['abs_error_s'] for m in matches]
    signed_errors = [m['error_s'] for m in matches]

    return {
        'tolerance_s': float(tolerance_s),
        'tp': int(tp),
        'fp': int(fp),
        'fn': int(fn),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'mean_abs_error_s': float(np.mean(abs_errors)) if abs_errors else float('nan'),
        'mean_signed_error_s': float(np.mean(signed_errors)) if signed_errors else float('nan'),
        'max_abs_error_s': float(np.max(abs_errors)) if abs_errors else float('nan'),
        'matches': matches,
    }


def calibrate_threshold_quantile(val_normal_scores, percentile: float = 99.5,
                                 timestamps_s=None) -> dict:
    """Подбор порога по квантилю score на val_normal.

    anomaly = (score >= threshold). percentile задаётся в процентах, например
    99.0 или 99.5. Возвращает порог и оценки доли/числа ложных срабатываний
    в час (наблюдаемую на val_normal и номинальную для независимых точек).
    """
    scores = np.asarray(val_normal_scores, dtype=float).ravel()
    if len(scores) == 0:
        raise ValueError("пустой массив val_normal_scores")
    if not np.all(np.isfinite(scores)):
        raise ValueError("val_normal_scores содержит NaN/inf")
    if not 0 < percentile < 100:
        raise ValueError("percentile должен быть в (0, 100)")

    if timestamps_s is None:
        duration_hours = len(scores) / 3600.0
    else:
        t = np.asarray(timestamps_s, dtype=float).ravel()
        if t.shape != scores.shape:
            raise ValueError("timestamps_s должен совпадать по длине с scores")
        duration_hours = float((t.max() - t.min()) / 3600.0)
        if duration_hours <= 0:
            duration_hours = len(scores) / 3600.0

    q = percentile / 100.0
    threshold = float(np.quantile(scores, q, method='higher'))
    flagged = scores >= threshold
    n_fp = int(flagged.sum())
    observed_fpr = n_fp / len(scores)
    sample_rate_per_hour = len(scores) / duration_hours
    nominal_fpr = 1.0 - q

    return {
        'percentile': float(percentile),
        'threshold': threshold,
        'n_points': int(len(scores)),
        'duration_hours': float(duration_hours),
        'false_positives': n_fp,
        'observed_fpr': float(observed_fpr),
        'false_alarms_per_hour': float(n_fp / duration_hours),
        'nominal_false_alarms_per_hour': float(nominal_fpr * sample_rate_per_hour),
    }


def calibrate_threshold_fa_budget(normal_scores, duration_hours: float,
                                  target_fa_per_hour: float) -> dict:
    """Порог по нормальным score для бюджета ложных тревог (FA/hour).

    anomaly = (score >= threshold). Из уникальных порогов выбирается самый
    низкий, при котором наблюдаемое число тревог / duration_hours <= budget.
    duration_hours должен быть суммарным временем нормальных участков.
    """
    s = np.asarray(normal_scores, dtype=float).ravel()
    s = s[np.isfinite(s)]
    if len(s) == 0:
        raise ValueError("пустой normal_scores")
    if duration_hours <= 0:
        raise ValueError("duration_hours должно быть > 0")
    if target_fa_per_hour < 0:
        raise ValueError("target_fa_per_hour должно быть >= 0")

    uniq_desc = np.unique(s)[::-1]
    budget = target_fa_per_hour * duration_hours
    chosen = None
    for thr in uniq_desc:
        n_alarm = int(np.sum(s >= thr))
        if n_alarm <= budget + 1e-12:
            chosen = float(thr)
        else:
            break
    if chosen is None:
        chosen = float(np.nextafter(s.max(), np.inf))
    n_alarm = int(np.sum(s >= chosen))
    return {
        'threshold': chosen,
        'target_fa_per_hour': float(target_fa_per_hour),
        'duration_hours': float(duration_hours),
        'false_alarms': n_alarm,
        'false_alarms_per_hour': float(n_alarm / duration_hours),
        'observed_fpr': float(n_alarm / len(s)),
    }


def false_alarms_per_hour(pred, normal_mask, duration_hours: float) -> dict:
    """Число ложных тревог (pred=1 на normal_mask) в час."""
    pred = _as_binary(pred)
    normal_mask = _as_binary(normal_mask)
    if pred.shape != normal_mask.shape:
        raise ValueError("pred и normal_mask разной длины")
    if duration_hours <= 0:
        raise ValueError("duration_hours должно быть > 0")
    n_fa = int(np.sum((pred == 1) & (normal_mask == 1)))
    n_normal = int(np.sum(normal_mask == 1))
    return {
        'false_alarms': n_fa,
        'normal_rows': n_normal,
        'normal_duration_hours': float(duration_hours),
        'false_alarms_per_hour': float(n_fa / duration_hours),
        'fpr_normal': float(n_fa / n_normal) if n_normal else float('nan'),
    }



def bounded_event_detection(y_true, y_pred, timestamps_s=None,
                            max_delay_s: float = 30.0,
                            episodes=None) -> dict:
    """Event-wise Recall с ограничением на окно обнаружения.

    Эпизод считается пойманным только если первый alarm внутри эпизода
    произошёл не позже max_delay_s секунд от начала эпизода.
    """
    y_true = _as_binary(y_true)
    y_pred = _as_binary(y_pred)
    if episodes is None:
        episodes = find_anomaly_episodes(y_true)
    if timestamps_s is None:
        t = np.arange(len(y_true), dtype=float)
    else:
        t = np.asarray(timestamps_s, dtype=float).ravel()
        if len(t) != len(y_true):
            raise ValueError("timestamps_s должен совпадать по длине с y_true")
    detected = 0
    delays = []
    events = []
    for s, e in episodes:
        alarms = np.flatnonzero(y_pred[s:e + 1] == 1)
        first = None
        delay = float('nan')
        ok = False
        if len(alarms) > 0:
            first_idx = s + int(alarms[0])
            delay = float(t[first_idx] - t[s])
            ok = delay <= max_delay_s
            if ok:
                detected += 1
                delays.append(delay)
                first = first_idx
        events.append({
            'start_idx': int(s), 'end_idx': int(e), 'detected_bounded': ok,
            'first_alarm_idx': first, 'delay_s': delay,
        })
    n = len(episodes)
    return {
        'max_delay_s': float(max_delay_s),
        'event_recall': float(detected / n) if n else float('nan'),
        'detected_events': int(detected),
        'total_events': int(n),
        'mean_detection_delay_s': float(np.mean(delays)) if delays else float('nan'),
        'events': events,
    }


def expected_random_event_recall(y_true, false_alarms_per_hour: float,
                                 timestamps_s=None, max_delay_s: float | None = None,
                                 episodes=None) -> float:
    """Ожидаемый случайный event recall при пуассоновском потоке ложных тревог.

    Для эпизода длительности L (или окна min(L, max_delay_s)) вероятность
    хотя бы одной случайной тревоги = 1 - exp(-lambda * L), lambda=FA/3600.
    """
    if false_alarms_per_hour < 0:
        raise ValueError("false_alarms_per_hour должно быть >= 0")
    y_true = _as_binary(y_true)
    if episodes is None:
        episodes = find_anomaly_episodes(y_true)
    if timestamps_s is None:
        t = np.arange(len(y_true), dtype=float)
    else:
        t = np.asarray(timestamps_s, dtype=float).ravel()
        if len(t) != len(y_true):
            raise ValueError("timestamps_s должен совпадать по длине с y_true")
    if len(episodes) == 0:
        return float('nan')
    lam = false_alarms_per_hour / 3600.0
    probs = []
    for s, e in episodes:
        duration = float(t[e] - t[s]) + 1.0
        if max_delay_s is not None:
            duration = min(duration, float(max_delay_s))
        probs.append(1.0 - np.exp(-lam * duration))
    return float(np.mean(probs))
