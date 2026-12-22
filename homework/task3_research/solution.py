"""Day-ahead PV prediction. Fit only on the supplied split, predict one day at a time."""
import numpy as np
import lightgbm as lgb

SEED = 2025
STEPS = 96
MEMBERS = ("weather", "history", "extended")
CONFIG = (9, 100, 0.7)


def days(frame, column):
    return frame[column].to_numpy(dtype=float).reshape(-1, STEPS)


def profile(ghi):
    """Smooth reference scale, estimated from the available daylight span."""
    lit = ghi > 0
    length = np.maximum(lit.sum(axis=1, keepdims=True), 1)
    start = lit.argmax(axis=1)[:, None]
    phase = (np.arange(STEPS) - start + 0.5) / length
    shape = np.maximum(0, np.sin(np.pi * np.clip(phase, 0, 1))) ** 1.25
    return np.maximum(40, shape * (18.5 * length - 115))


def power_terms(ghi, temp):
    g = ghi / 1000
    columns = [g, g**2]
    if temp is not None:
        columns.append(g * (temp - 20) / 10)
    return np.stack(columns, axis=-1)


def fit_power(frame, use_temp):
    temp = frame.lmd_temp.to_numpy() if use_temp else None
    x = power_terms(frame.lmd_ghi.to_numpy(), temp)
    y = (frame.power_mw / frame.capacity_mw).to_numpy()
    return np.linalg.lstsq(x, y, rcond=None)[0]


def moving_average(x, radius):
    padded = np.pad(x, ((0, 0), (radius, radius)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * radius + 1, axis=1).mean(axis=2)


def features(ghi, temp, previous, mode, use_temp):
    """All within-day operations use only the 96 forecasts available at midnight."""
    ref = profile(ghi)
    relative = ghi / ref
    amount = ghi.sum(axis=1, keepdims=True)
    level = amount / ref.sum(axis=1, keepdims=True)
    rough = np.abs(np.diff(ghi, n=2)).sum(axis=1, keepdims=True) / np.maximum(amount, 1)
    columns = [relative, level, relative - level, rough]
    for radius in (1, 3, 8):
        smooth = moving_average(ghi, radius)
        columns.append((ghi - smooth) / ref)
    columns.extend([moving_average(relative, 3), moving_average(relative, 8)])
    if use_temp and mode in MEMBERS:
        columns.append(np.abs(np.diff(temp, n=2)).mean(axis=1, keepdims=True))
    if mode in ("history", "extended"):
        history_ghi, history_temp = previous
        past_scale = profile(history_ghi.reshape(-1, STEPS)).sum(axis=1).reshape(-1, 7)
        recent = history_ghi.sum(axis=2) / past_scale
        columns.extend([recent[:, -1:], recent.mean(axis=1, keepdims=True)])
        if use_temp:
            columns.append(temp.mean(axis=1, keepdims=True) - history_temp.mean(axis=(1, 2))[:, None])
        if mode == "extended":
            yesterday = history_ghi[:, -1]
            variation = np.abs(np.diff(yesterday, n=2)).sum(axis=1, keepdims=True)
            columns.extend([level - recent[:, -1:], variation / past_scale[:, -1:],
                            moving_average(np.abs(ghi - moving_average(ghi, 1)), 4) / ref,
                            relative - moving_average(relative, 5),
                            relative - moving_average(relative, 2)])
    return np.stack(np.broadcast_arrays(*columns), axis=-1), ref


def prior_week(values):
    # The last sliding window would include the day being predicted.
    return np.lib.stride_tricks.sliding_window_view(values, 7, axis=0)[:-1].transpose(0, 2, 1)


def training_rows(frame, mode, use_temp):
    ghi = days(frame, "nwp_ghi")[7:]
    temp = days(frame, "nwp_temp")[7:]
    actual = days(frame, "lmd_ghi")
    previous = (prior_week(actual), prior_week(days(frame, "lmd_temp")))
    x, ref = features(ghi, temp, previous, mode, use_temp)
    lit = ghi > 0
    return x[lit], ((actual[7:] - ghi) / ref)[lit], ref[lit] / 500


def fit_variant(train, mode, leaves=9, rounds=75, fraction=1.0, use_temp=True):
    groups = {site: frame.sort_values("time") for site, frame in train.groupby("site")}
    power = {site: fit_power(frame, use_temp) for site, frame in groups.items()}
    rows = [training_rows(frame, mode, use_temp) for frame in groups.values()]
    x, y, weight = [np.concatenate(parts) for parts in zip(*rows)]
    params = dict(objective="regression_l1", learning_rate=0.055, num_leaves=leaves,
                  min_data_in_leaf=100, max_bin=100, seed=SEED, num_threads=2,
                  feature_fraction=fraction,
                  deterministic=True, force_col_wise=True, verbosity=-1)
    model = lgb.train(params, lgb.Dataset(x, label=y, weight=weight), num_boost_round=rounds)
    return mode, model, power, use_temp


def correct_ghi(models, ghi, temp, previous):
    mode, model, _, use_temp = models
    x, ref = features(ghi, temp, previous, mode, use_temp)
    adjustment = model.predict(x.reshape(-1, x.shape[-1]), num_threads=2).reshape(ghi.shape)
    return np.where(ghi > 0, np.maximum(0, ghi + ref * adjustment), 0)


def forecast_batch(models, site, ghi, temp, previous):
    _, _, power, use_temp = models
    corrected = correct_ghi(models, ghi, temp, previous)
    terms = power_terms(corrected, temp if use_temp else None)
    return np.clip(terms @ power[site], 0, 1)


def fit(train, *, use_temp=True, legacy=None):
    from weather_models import fit_weather

    if legacy is None:
        legacy = [fit_variant(train, mode, *CONFIG, use_temp) for mode in MEMBERS]
    return {"legacy": legacy, "weather": fit_weather(train, use_temp), "use_temp": use_temp}


def predict_ensemble(models, site, ghi, temp, previous, conversion=None):
    from weather_models import weather_irradiance

    # A conversion override lets the historical-temperature control share the
    # same irradiance models while using only temperatures known by yesterday.
    model_temp = temp if models["use_temp"] else None
    coefficients = models["legacy"][0][2][site]
    power_temp = model_temp
    if conversion is not None:
        coefficients, power_temp = conversion
    legacy_ghi = [correct_ghi(legacy, ghi, model_temp, previous) for legacy in models["legacy"]]
    point, regime_linear, regime_tree = weather_irradiance(models["weather"], ghi, model_temp, previous)

    def to_power(irradiance):
        return np.clip(power_terms(irradiance, power_temp) @ coefficients, 0, 1)

    legacy = np.mean([to_power(irradiance) for irradiance in legacy_ghi], axis=0)
    regimes = (to_power(regime_linear) + to_power(regime_tree)) / 2
    return (legacy + to_power(point) + regimes) / 3


def predict(models, history, forecast):
    previous = (days(history, "lmd_ghi")[None], days(history, "lmd_temp")[None])
    site = forecast.site.iloc[0]
    ghi, temp = days(forecast, "nwp_ghi"), days(forecast, "nwp_temp")
    ratios = predict_ensemble(models, site, ghi, temp, previous)
    return ratios[0] * forecast.capacity_mw.to_numpy()
