"""Post-evaluation summaries only. No held-out observations enter model fitting."""
import numpy as np
import pandas as pd

import solution as pv
from evaluate import CACHE, OUT, HOLD, errors

LIGHT = ["weak", "mid", "strong"]
TEMP = ["low", "mild", "high"]


def read(name):
    f = pd.read_csv(CACHE / (name + ".csv.gz"), parse_dates=["time"])
    f["day"] = f.time.dt.normalize()
    f["light"] = pd.cut(f.nwp_ghi, [0, 200, 500, np.inf], labels=LIGHT)
    f["temp"] = pd.cut(f.nwp_temp, [-np.inf, 15, 25, np.inf], labels=TEMP)
    return f


def save(frame, name):
    frame.to_csv(OUT / (name + ".csv"), float_format="%.6f", encoding="utf-8-sig")


def group_stats(f):
    data = f[["site", "day", "light", "temp"]].join(errors(f))
    data["gain"] = data.past_temp - data.ensemble
    data["all_temp_gain"] = data.no_temp - data.ensemble
    data["count"] = 1
    data["station_day"] = data.site + data.day.dt.strftime("%m%d")
    return data


def summarize_groups(data):
    fields = ["ridge", "no_temp", "past_temp", "ensemble", "gain", "all_temp_gain"]
    stats = dict.fromkeys(fields, "mean")
    stats.update(count="sum", station_day="nunique")
    return data.groupby(["light", "temp"], observed=False).agg(stats)


def paired_intervals(data, block=7, repeats=3000):
    # Resample the same dates for all sites and all methods, retaining within-day dependence.
    rng = np.random.default_rng(pv.SEED)
    dates = pd.Index(data.day.unique()).sort_values()
    n = len(dates)
    starts = rng.integers(n, size=(repeats, int(np.ceil(n / block))))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(repeats, -1)[:, :n]
    result = []

    def difference(mask, first, second):
        delta = (data[first] - data[second]).where(mask)
        sums = delta.groupby(data.day).agg(["sum", "count"]).reindex(dates).to_numpy()
        sampled = sums[indices].sum(axis=1)
        sims = np.divide(sampled[:, 0], sampled[:, 1], out=np.full(repeats, np.nan),
                         where=sampled[:, 1] > 0)
        return delta.mean(), sims

    def record(label, value, draws):
        left, right = np.nanpercentile(draws, [2.5, 97.5])
        result.append([label, value, left, right])

    for method in ["ridge", "legacy", "no_temp", "past_temp"]:
        record(method, *difference(data["count"] > 0, method, "ensemble"))
    groups = {}
    for label in LIGHT:
        groups[label] = difference(data.light == label, "past_temp", "ensemble")
        record(label, *groups[label])
    record("strong_minus_weak", groups["strong"][0] - groups["weak"][0],
           groups["strong"][1] - groups["weak"][1])
    return pd.DataFrame(result, columns=["contrast", "estimate", "low", "high"]).set_index("contrast")


def response():
    raw = pd.read_csv("train.csv", parse_dates=["time"])
    data = raw[raw.time < HOLD]
    rows, slopes, memory = [], [], []
    for site, frame in data.groupby("site"):
        ghi = pv.days(frame, "lmd_ghi")
        index = pd.Series(ghi.sum(axis=1) / pv.profile(ghi).sum(axis=1))
        memory.append([site] + [index.autocorr(lag) for lag in range(1, 8)])
        for center in [100, 300, 600]:
            band = frame[(frame.lmd_ghi >= center - 50) & (frame.lmd_ghi < center + 50)]
            x = (band.lmd_ghi.to_numpy() - center) / 50
            t = (band.lmd_temp.to_numpy() - 20) / 10
            y = (100 * band.power_mw / band.capacity_mw).to_numpy()
            design = np.column_stack([np.ones(len(band)), x, x**2, t])
            slope = np.linalg.lstsq(design, y, rcond=None)[0][-1]
            # Hour and month indicators adjust for common time-of-day and seasonal effects.
            hour = pd.get_dummies(band.time.dt.hour, drop_first=True, dtype=float)
            month = pd.get_dummies(band.time.dt.month, drop_first=True, dtype=float)
            adjusted = np.column_stack([hour, month, design])
            adjusted_slope = np.linalg.lstsq(adjusted, y, rcond=None)[0][-1]
            slopes.append([site, center, len(band), slope, adjusted_slope])
        a, b, c = pv.fit_power(frame, True)
        rows.append([site, a, b, c, 10*a + 3*b, 10*a + 11*b, 10*c, 60*c])
    table = pd.DataFrame(rows, columns=["site", "a", "b", "c", "100to200", "500to600",
                                         "10C_at100", "10C_at600"]).set_index("site")
    save(pd.DataFrame(memory, columns=["site", *range(1, 8)]).set_index("site"), "memory")
    save(pd.DataFrame(slopes, columns=["site", "ghi", "n", "slope", "adjusted"]).set_index(["site", "ghi"]), "slopes")
    save(table, "response")
    return table


def shrinkage_check():
    """Explore smaller corrections using only prior monthly development scores."""
    dev = read("dev")
    raw = pd.read_csv("train.csv", parse_dates=["time"])
    raw = raw[raw.time < HOLD]
    records = []
    for month, test in dev.groupby(dev.time.dt.month):
        train = raw[raw.time < test.day.min()]
        site_scores = []
        for site, block in test.groupby("site"):
            coeff = pv.fit_power(train[train.site == site], True)
            terms = pv.power_terms(block.nwp_ghi.to_numpy(), block.nwp_temp.to_numpy())
            direct = np.clip(terms @ coeff, 0, 1)
            scores = []
            for weight in (0, .5, .75, 1):
                mix = direct + weight * (block.ensemble.to_numpy() - direct)
                scores.append(100 * np.mean(np.abs(mix - block.truth.to_numpy())))
            site_scores.append(scores)
        records.append([month, *np.mean(site_scores, axis=0)])
    grid = ["w0", "w50", "w75", "w100"]
    table = pd.DataFrame(records, columns=["month", *grid]).set_index("month")
    for month in table.index[2:]:
        winner = table.loc[table.index < month, grid].mean().idxmin()
        table.loc[month, "prior_choice"] = winner
        table.loc[month, "forward_score"] = table.loc[month, winner]
    save(table, "shrinkage")


def main():
    shrinkage_check()
    response()
    all_stats, intervals, sites, daily = {}, {}, {}, {}
    for name in ["dev", "hold", "default"]:
        frame = read(name)
        data = group_stats(frame)
        all_stats[name] = summarize_groups(data)
        sites[name] = data.groupby("site")[["ridge", "legacy", "no_temp", "past_temp", "ensemble"]].mean()
        daily[name] = data.groupby(["site", "day"])[["ridge", "legacy", "no_temp", "past_temp", "ensemble"]].mean()
        if name != "default":
            intervals[name] = paired_intervals(data)
    for name, values in [("conditions", all_stats), ("paired", intervals),
                         ("sites", sites), ("days", daily)]:
        save(pd.concat(values, names=["period"]), name)


if __name__ == "__main__":
    main()
