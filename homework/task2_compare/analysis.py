"""Analyze saved predictions: diagnostics, NWP scenarios and error-case plots."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    MODEL_NAMES, REPO_ROOT, configure_source_paths, NEGATIVE_POWER_TOLERANCE, load_pvod,
)

def negative_prediction_stats(values, tolerance=NEGATIVE_POWER_TOLERANCE):
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Negative-power tolerance must be finite and nonnegative')
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite prediction vector')
    raw = values < 0
    substantive = values < -tolerance
    roundoff = raw & ~substantive
    return {
        'negative_prediction_count': int(substantive.sum()),
        'negative_prediction_fraction': float(substantive.mean()),
        'raw_negative_prediction_count': int(raw.sum()),
        'raw_negative_prediction_fraction': float(raw.mean()),
        'roundoff_negative_count': int(roundoff.sum()),
        'roundoff_negative_fraction': float(roundoff.mean()),
        'negative_tolerance': float(tolerance),
        'min_prediction': float(values.min()),
    }

IRRADIANCE = 'nwp_globalirrad'


def change_score(series, origin, h=96):
    previous_times = pd.date_range(end=origin, periods=h, freq='15min')
    next_times = pd.date_range(start=origin, periods=h + 1, freq='15min')[1:]
    previous = series.reindex(previous_times).to_numpy(dtype=float)
    following = series.reindex(next_times).to_numpy(dtype=float)
    if not np.isfinite(previous).all() or not np.isfinite(following).all():
        raise ValueError(f'Incomplete NWP windows around {origin}')
    return float(np.abs(following - previous).sum() / max(np.abs(previous).sum(), 1.0))


def classify_windows(history, forecast_keys, train_end, h=96, step=96):
    """Use no actual power or test-distribution statistics in classification."""
    rows, thresholds = [], []
    for uid, group in history.groupby('unique_id', sort=False):
        group = group.sort_values('ds')
        series = group.set_index('ds')[IRRADIANCE]
        training_dates = pd.DatetimeIndex(group.loc[group.ds <= train_end, 'ds'])
        positions = range(len(training_dates) - h - 1, h - 2, -step)
        train_scores = [change_score(series, training_dates[pos], h) for pos in positions]
        if not train_scores:
            raise ValueError('Insufficient training records for the weather threshold')
        threshold = float(np.median(train_scores))
        thresholds.append({
            'unique_id': uid, 'threshold': threshold,
            'training_window_count': len(train_scores), 'train_end': str(train_end),
            'rule': 'training-window median of normalized L1 NWP irradiance change',
        })
        origins = forecast_keys.loc[forecast_keys.unique_id == uid, 'origin'].unique()
        for origin in origins:
            origin = pd.Timestamp(origin)
            score = change_score(series, origin, h)
            rows.append({
                'unique_id': uid, 'origin': origin, 'nwp_change_score': score,
                'scenario': 'nwp_stable' if score <= threshold else 'nwp_changed',
            })
    cases = pd.DataFrame(rows)
    if cases.empty:
        raise ValueError('No matching forecast windows for scenario analysis')
    if not {'nwp_stable', 'nwp_changed'}.issubset(set(cases.scenario)):
        raise ValueError('Only one NWP scenario occurs in this sample; two-scene requirement is not yet satisfied. Do not retune the threshold on test errors.')
    return cases, thresholds

def plot_error_case(window, weather, models, output):
    actual = window.loc[window.model == models[0]].sort_values('ds')
    fig, (power_ax, weather_ax) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    power_ax.plot(actual.ds, actual.y, color='black', linewidth=2, label='Actual')
    for model in models:
        part = window.loc[window.model == model].sort_values('ds')
        power_ax.plot(part.ds, part.y_pred, label=model, alpha=.85)
    power_ax.set_title(f'Largest mean window MAE | {actual.unique_id.iloc[0]} | origin {actual.origin.iloc[0]}')
    power_ax.set_ylabel('Power (source data unit)')
    power_ax.legend()
    for column in ('nwp_globalirrad', 'lmd_totalirrad'):
        if column in weather:
            weather_ax.plot(weather.ds, weather[column], label=column)
    weather_ax.set_ylabel('Irradiance (source values)')
    weather_ax.set_xlabel('Dataset timestamp; timezone not inferred')
    weather_ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output / 'case.png', dpi=180)
    plt.close(fig)


KEYS = ['unique_id', 'origin', 'ds', 'lead']


def read_predictions(path):
    models = list(MODEL_NAMES)
    df = pd.read_csv(path, parse_dates=['origin', 'ds'])
    required = set(KEYS + ['model', 'y', 'y_pred'])
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    df = df.loc[df.model.isin(models)].copy()
    if set(df.model.unique()) != set(models):
        raise ValueError(f'Required models not found: {models}. Check the input predictions file.')
    reference = None
    for model in models:
        part = df.loc[df.model == model].sort_values(KEYS)
        if part.duplicated(KEYS).any() or part[KEYS].isna().any().any():
            raise ValueError(f'Duplicate or missing prediction keys: {model}')
        current = part[KEYS + ['y']].reset_index(drop=True)
        if reference is None:
            reference = current
        elif not current.equals(reference):
            raise ValueError('Models must have identical evaluation points and actuals')
        if not np.isfinite(part[['y', 'y_pred']].to_numpy(dtype=float)).all():
            raise ValueError(f'Nonfinite predictions or actuals: {model}')
        for _, group in part.groupby(['unique_id', 'origin']):
            if sorted(group.lead.tolist()) != list(range(1, 97)):
                raise ValueError('Every window must contain leads 1 through 96')
            expected = group.origin + pd.to_timedelta(group.lead * 15, unit='min')
            if not expected.equals(group.ds):
                raise ValueError('Prediction leads do not match target timestamps')
    df['absolute_error'] = (df.y - df.y_pred).abs()
    df['squared_error'] = (df.y - df.y_pred) ** 2
    return df



def summarize(df):
    rows = []
    for scenario, subset in [('overall', df), *df.groupby('scenario')]:
        for model, group in subset.groupby('model'):
            rows.append({
                'scenario': scenario, 'model': model, 'n_points': len(group),
                'n_windows': len(group[['unique_id', 'origin']].drop_duplicates()),
                'mae': group.absolute_error.mean(),
                'rmse': np.sqrt(group.squared_error.mean()),
                'mean_actual_power': group.y.mean(),
                'zero_actual_fraction': (group.y == 0).mean(),
                **negative_prediction_stats(group.y_pred.to_numpy()),
            })
    return pd.DataFrame(rows)


def analyze(input_path, output, repo, overwrite=False):
    """Write one scenario table and one error-case plot; do not train."""
    if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not overwrite)):
        raise ValueError(f'Analysis directory is nonempty: {output}. Use --overwrite to replace the two analysis files.')
    df = read_predictions(input_path)
    settings = json.loads((input_path.parent / 'settings.json').read_text(encoding='utf-8'))
    train_end = pd.Timestamp(settings['boundaries']['train_end'])
    if df.ds.min() <= train_end:
        raise ValueError('Analysis input includes outer training targets')
    configure_source_paths(repo)
    history = load_pvod(repo).history
    keys = df[['unique_id', 'origin']].drop_duplicates()
    cases, thresholds = classify_windows(history, keys, train_end)
    if len(thresholds) != 1:
        raise ValueError('This experiment expects one PVOD series')
    df = df.merge(cases, on=['unique_id', 'origin'], validate='many_to_one', how='left')
    if df.scenario.isna().any():
        raise ValueError('Some forecast windows lack weather classifications')
    scores = summarize(df)
    scores['nwp_change_threshold'] = thresholds[0]['threshold']
    scores['threshold_training_windows'] = thresholds[0]['training_window_count']
    window_scores = df.groupby(['unique_id', 'origin', 'model'], as_index=False).agg(mae=('absolute_error', 'mean'))
    worst = window_scores.groupby(['unique_id', 'origin']).mae.mean().idxmax()
    window = df.loc[(df.unique_id == worst[0]) & (df.origin == worst[1])].sort_values('ds')
    weather = history.loc[(history.unique_id == worst[0]) & history.ds.isin(window.ds)].sort_values('ds')
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / 'scores.csv', index=False)
    plot_error_case(window, weather, list(MODEL_NAMES), output)
    case_scores = window.groupby('model').agg(mae=('absolute_error', 'mean'), mse=('squared_error', 'mean'))
    case_scores['rmse'] = np.sqrt(case_scores.pop('mse'))
    winners = window_scores.loc[window_scores.groupby(['unique_id', 'origin']).mae.idxmin()].model.value_counts().to_dict()
    print(scores.to_string(index=False))
    print('Worst window origin:', worst[1])
    print(case_scores.to_string())
    print('Window winner counts:', winners)
    print('Saved scores.csv and case.png to', output.resolve())
    return scores, case_scores, winners


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent / 'outputs' / 'predictions.csv')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'analysis')
    parser.add_argument('--repo', type=Path, default=REPO_ROOT)
    parser.add_argument('--overwrite', action='store_true', help='Replace scores.csv and case.png in an existing analysis directory.')
    args = parser.parse_args()
    analyze(args.input.resolve(), args.output.resolve(), args.repo.resolve(), args.overwrite)
