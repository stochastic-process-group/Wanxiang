"""Expanding-window model comparisons and a fixed final time block."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import solution as pv

OUT = Path("results")
CACHE = Path("outputs")
HOLD = pd.Timestamp("2025-10-29")
OFFICIAL = pd.Timestamp("2025-11-30")
SPECS = {
    "solar": ("solar", 9, 75, 1.0, False),
    "thermal": ("thermal", 9, 75),
    "weather": ("weather", 9, 75),
    "history": ("history", 9, 75),
    "small": ("history", 5, 50),
    "large": ("history", 15, 110),
    "extended": ("extended", 9, 75),
    **{"sub_" + key: (key, *pv.CONFIG) for key in pv.MEMBERS},
    **{"cold_" + key: (key, *pv.CONFIG, False) for key in pv.MEMBERS},
}
DIRECT = ["naive", "ridge", "curve", "additive", "interaction"]
METHODS = DIRECT + list(SPECS) + ["legacy", "no_temp", "past_temp", "ensemble"]


def design(frame):
    g = frame.nwp_ghi.to_numpy() / 1000
    t = (frame.nwp_temp.to_numpy() - 20) / 10
    return np.column_stack([g, g**2, t * (g > 0), t * g])


def controls(train, test):
    # The original ridge includes a unit penalty and no intercept.
    x, z = design(train), design(test)
    y = (train.power_mw / train.capacity_mw).to_numpy()
    coef = (x[:, 0] @ y) / (x[:, 0] @ x[:, 0] + 1.0)
    preds = {"ridge": z[:, 0] * coef}
    for name, indices in [("curve", [0, 1]), ("additive", [0, 1, 2]), ("interaction", [0, 1, 2, 3])]:
        beta = np.linalg.lstsq(x[:, indices], y, rcond=None)[0]
        preds[name] = z[:, indices] @ beta
    return {k: np.clip(v, 0, 1) for k, v in preds.items()}


def evaluate(data, start, end, fold):
    train = data[data.time < start]
    models = {key: pv.fit_variant(train, *spec) for key, spec in SPECS.items()}
    full = pv.fit(train, legacy=[models["sub_" + key] for key in pv.MEMBERS])
    without_temp = pv.fit(train, use_temp=False, legacy=[models["cold_" + key] for key in pv.MEMBERS])
    window = data[(data.time >= start - pd.Timedelta(days=7)) & (data.time < end)]
    parts = []
    for site, frame in window.groupby("site"):
        test = frame.iloc[7 * pv.STEPS:]
        forecast = test[["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]]
        ghi, temp = [pv.days(forecast, col) for col in ("nwp_ghi", "nwp_temp")]
        previous = tuple(pv.prior_week(pv.days(frame, col)) for col in ("lmd_ghi", "lmd_temp"))
        capacity = test.capacity_mw.to_numpy()
        predictions = controls(train[train.site == site], forecast)
        predictions["naive"] = frame.power_mw.to_numpy()[6 * pv.STEPS:-pv.STEPS] / capacity
        for name, model in models.items():
            predictions[name] = pv.forecast_batch(model, site, ghi, temp, previous).ravel()
        predictions["legacy"] = np.mean([predictions["sub_" + key] for key in pv.MEMBERS], axis=0)
        predictions["ensemble"] = pv.predict_ensemble(full, site, ghi, temp, previous).ravel()
        predictions["no_temp"] = pv.predict_ensemble(without_temp, site, ghi, temp, previous).ravel()
        conversion = (full["legacy"][0][2][site], previous[1].mean(axis=1))
        predictions["past_temp"] = pv.predict_ensemble(without_temp, site, ghi, temp, previous, conversion).ravel()
        result = test[["site", "time", "nwp_ghi", "nwp_temp", "lmd_ghi", "capacity_mw"]].copy()
        result["truth"] = test.power_mw / capacity
        result["fold"] = fold
        for name, pred in predictions.items():
            result[name] = pred
        parts.append(result)
    return pd.concat(parts, ignore_index=True)


def errors(frame):
    return frame[METHODS].sub(frame.truth, axis=0).abs() * 100


def summary(frame):
    return errors(frame).groupby(frame.site).mean().mean()


def main(final):
    data = pd.read_csv("train.csv", parse_dates=["time"]).sort_values(["site", "time"])
    assert not data.isna().any().any()
    assert data.groupby("site").time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    OUT.mkdir(exist_ok=True)
    if final:
        end = pd.Timestamp("2026-01-01")
        hold = evaluate(data, HOLD, end, "hold")
        similar = hold[((hold.time.dt.normalize() - HOLD).dt.days % 8) == 7]
        default = evaluate(data, OFFICIAL, end, "default")
        default = default[((default.time.dt.normalize() - OFFICIAL).dt.days % 8) == 7]
        assert np.allclose(summary(default)[["naive", "ridge"]], [2.4727, 1.8383], atol=0.00005)
        groups = {"hold": hold, "every8": similar, "default": default}
        name = "final"
    else:
        dates = [*pd.date_range("2025-03-01", "2025-10-01", freq="MS"), HOLD]
        groups = {}
        development = data[data.time < HOLD]
        for start, end in zip(dates, dates[1:]):
            month = start.strftime("%m")
            groups[month] = evaluate(development, start, end, month)
            print(month, summary(groups[month])[["ridge", "ensemble"]].round(4).to_dict(), flush=True)
        groups["dev"] = pd.concat(groups.values(), ignore_index=True)
        name = "development"
    scores = pd.DataFrame({key: summary(value) for key, value in groups.items()}).T
    print(scores.round(4).to_string())
    scores.to_csv(OUT / (name + ".csv"), float_format="%.7f")
    # Recompute these local intermediates when regenerating the charts.
    CACHE.mkdir(exist_ok=True)
    for key in (["hold", "default"] if final else ["dev"]):
        groups[key].to_csv(CACHE / (key + ".csv.gz"), index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Run the reserved period and course split.")
    main(parser.parse_args().final)
