"""Weather-dependent irradiance corrections for the one-day forecasting interface."""

import lightgbm as lgb
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from solution import STEPS, days, features, prior_week, profile

REGIMES = 3
CLOCK = np.arange(STEPS)
SIN = np.sin(2 * np.pi * (CLOCK - 25) / STEPS)
COS = np.cos(2 * np.pi * (CLOCK - 25) / STEPS)


def broadcast_columns(columns):
    return np.stack(np.broadcast_arrays(*columns), axis=-1)


def daylight_core(reference, fraction):
    return reference > fraction * reference.max(axis=1, keepdims=True)


def roughness(values):
    return np.abs(np.diff(values, n=2, axis=1))


def log_roughness(values):
    return np.log(roughness(values).mean(axis=1, keepdims=True).clip(1e-4))


def multiscale_features(ghi, temp, history_ghi, reference):
    relative = ghi / reference
    level = ghi.sum(axis=1, keepdims=True) / reference.sum(axis=1, keepdims=True)
    light = ghi > 0
    duration = np.maximum(1, light.sum(axis=1, keepdims=True))
    phase = (CLOCK + 0.5 - light.argmax(axis=1)[:, None]) / duration
    smooth = [gaussian_filter1d(relative, radius, axis=1) for radius in (1, 2, 4, 7)]
    columns = [relative, phase, np.abs(phase - 0.5), reference / 1000]
    if temp is not None:
        trend = (temp.mean(axis=1, keepdims=True)
                 + (temp @ SIN[:, None]) * SIN / 48
                 + (temp @ COS[:, None]) * COS / 48)
        anomaly = temp - trend
        columns.extend([temp / 20, anomaly])
    columns.extend(smooth)
    columns.extend(relative - value for value in smooth)
    columns.append(level)
    if temp is not None:
        columns.append(log_roughness(temp))
    yesterday = history_ghi[:, -1]
    history_level = yesterday.sum(axis=1, keepdims=True) / profile(yesterday).sum(axis=1, keepdims=True)
    columns.extend([log_roughness(relative),
                    log_roughness(ghi / np.maximum(ghi.max(axis=1, keepdims=True), 1)),
                    history_level, duration])
    if temp is not None:
        columns.append(np.sqrt((anomaly**2).mean(axis=1, keepdims=True)))
    core = daylight_core(reference, 0.5)
    count = np.maximum(1, core.sum(axis=1, keepdims=True))
    columns.extend([(relative * core).sum(axis=1, keepdims=True) / count,
                    np.sqrt((((relative - level) * core)**2).sum(axis=1, keepdims=True) / count)])
    return broadcast_columns(columns)


def weather_indicators(ghi, reference):
    core = daylight_core(reference, 0.42)
    count = np.maximum(1, core.sum(axis=1))
    relative = ghi / reference
    strength = ghi.sum(axis=1) / reference.sum(axis=1)
    variability = (roughness(relative) * core[:, 1:-1]).sum(axis=1) / count
    spread = np.sqrt((((relative - strength[:, None]) * core)**2).sum(axis=1) / count)
    return strength, np.log(variability.clip(0.003)), spread


def regime_features(ghi, temp, previous, reference):
    history_ghi, history_temp = previous
    observed = history_ghi.reshape(-1, STEPS)
    history_state = np.stack(weather_indicators(observed, profile(observed))[:2], axis=-1)
    history_state = history_state.reshape(len(ghi), 7, 2)

    columns = list(weather_indicators(ghi, reference))
    use_temp = temp is not None
    if use_temp:
        columns.extend([np.log(roughness(temp).mean(axis=1).clip(0.005)),
                        (temp.mean(axis=1) - history_temp[:, -1].mean(axis=1)) / 8])
    daily = np.column_stack(columns)

    hourly, _ = features(ghi, temp, previous, "extended", use_temp)
    if use_temp:
        hourly_columns = [hourly[:, :, :7], hourly[:, :, 9:12], hourly[:, :, 14:]]
    else:
        hourly_columns = [hourly[:, :, :7], hourly[:, :, 9:11], hourly[:, :, 12:]]
    repeated_daily = np.broadcast_to(daily[:, None], (len(ghi), STEPS, daily.shape[1]))
    local = np.concatenate([*hourly_columns, repeated_daily], axis=2)
    return daily, local, history_state


def gate_features(daily, past, scaler, clustering):
    probabilities = clustering.predict_proba(scaler.transform(past.reshape(-1, 2)))
    probabilities = probabilities.reshape(len(daily), 7, REGIMES)
    return np.column_stack([daily, probabilities[:, -1], probabilities[:, -2],
                            probabilities[:, -4:].mean(axis=1), past[:, -1, 0],
                            past[:, :, 0].mean(axis=1)])


def fit_weather(train, use_temp):
    rows = []
    for _, frame in train.groupby("site"):
        frame = frame.sort_values("time")
        ghi = days(frame, "nwp_ghi")[7:]
        temp = days(frame, "nwp_temp")[7:] if use_temp else None
        observed = days(frame, "lmd_ghi")
        previous = (prior_week(observed), prior_week(days(frame, "lmd_temp")))
        reference = profile(ghi)
        multi = multiscale_features(ghi, temp, previous[0], reference)
        daily, local, past = regime_features(ghi, temp, previous, reference)
        rows.append((ghi, observed[7:], reference, multi, daily, local, past))
    ghi, observed, reference, multi, daily, local, past = [
        np.concatenate(column) for column in zip(*rows)
    ]
    daylight = ghi > 0
    weights = reference / 500
    residual = (observed - ghi) / reference
    point_model = lgb.train(
        dict(objective="regression_l1", learning_rate=0.045, num_leaves=15, min_data_in_leaf=90,
             feature_fraction=0.78, verbosity=-1, num_threads=3, seed=2025,
             deterministic=True, force_col_wise=True),
        lgb.Dataset(multi[daylight], label=residual[daylight], weight=weights[daylight]),
        num_boost_round=150,
    )

    indicators = np.column_stack(weather_indicators(observed, reference)[:2])
    scaler = StandardScaler().fit(indicators)
    scaled = scaler.transform(indicators)
    clustering = GaussianMixture(REGIMES, random_state=44, n_init=4, reg_covar=0.015).fit(scaled)
    regimes = clustering.predict(scaled)
    context = gate_features(daily, past, scaler, clustering)
    logistic = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                             LogisticRegression(C=0.075, max_iter=220))
    logistic.fit(context, regimes)
    tree = lgb.train(
        dict(objective="multiclass", num_class=REGIMES, learning_rate=0.07, num_leaves=7,
             min_data_in_leaf=17, verbosity=-1, num_threads=3, seed=7, deterministic=True),
        lgb.Dataset(context, label=regimes), num_boost_round=72,
    )

    relative = observed / reference
    experts = []
    for regime in range(REGIMES):
        selected = (regimes == regime)[:, None] & daylight
        x, y, w = local[selected], relative[selected], weights[selected]
        linear = make_pipeline(StandardScaler(), Ridge(alpha=50))
        linear.fit(x, y, ridge__sample_weight=w)
        nonlinear = lgb.train(
            dict(objective="regression", learning_rate=0.065, num_leaves=5,
                 min_data_in_leaf=70, verbosity=-1, num_threads=2, seed=8, deterministic=True),
            lgb.Dataset(x, label=y, weight=w), num_boost_round=65,
        )
        linear_predictions = linear.predict(x)
        tree_predictions = nonlinear.predict(x, num_threads=2)
        widths = [max(0.042, 1.3 * np.average(np.abs(pred - y), weights=w))
                  for pred in (linear_predictions, tree_predictions)]
        experts.append((linear, nonlinear, widths))
    return point_model, scaler, clustering, logistic, tree, experts


def mixture_median(means, widths, probabilities):
    low = np.zeros(means.shape[:2])
    high = np.full_like(low, 1.5)
    for _ in range(15):
        mid = (low + high) / 2
        cdf = np.sum(ndtr((mid[:, :, None] - means) / widths) * probabilities[:, None], axis=2)
        low = np.where(cdf < 0.5, mid, low)
        high = np.where(cdf < 0.5, high, mid)
    return (low + high) / 2


def weather_irradiance(model, ghi, temp, previous):
    point_model, scaler, clustering, logistic, tree, experts = model
    reference = profile(ghi)
    multi = multiscale_features(ghi, temp, previous[0], reference)
    adjustment = point_model.predict(multi.reshape(-1, multi.shape[-1]), num_threads=2)
    point = ghi + reference * adjustment.reshape(ghi.shape)

    daily, local, past = regime_features(ghi, temp, previous, reference)
    context = gate_features(daily, past, scaler, clustering)
    probabilities = 0.55 * logistic.predict_proba(context) + 0.45 * tree.predict(context, num_threads=2)
    slots = local.reshape(-1, local.shape[-1])
    linear = np.stack([linear.predict(slots).reshape(ghi.shape) for linear, _, _ in experts], axis=-1)
    nonlinear = np.stack([tree.predict(slots, num_threads=2).reshape(ghi.shape) for _, tree, _ in experts], axis=-1)
    widths = np.array([spread for _, _, spread in experts]).T
    regimes_linear = reference * mixture_median(linear, widths[0], probabilities)
    regimes_nonlinear = reference * mixture_median(nonlinear, widths[1], probabilities)
    return [np.where(ghi > 0, np.maximum(0, predicted), 0)
            for predicted in (point, regimes_linear, regimes_nonlinear)]
