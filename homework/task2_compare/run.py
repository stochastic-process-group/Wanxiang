"""Run the Task 2 three-method experiment using the original route B pipeline."""
import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from config import (
    ExperimentConfig, MODEL_NAMES, REPO_ROOT, SVR_CANDIDATES,
    configure_source_paths, load_pvod,
)

def _json_default(value):
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, 'tolist'):
        return value.tolist()
    return repr(value)


def save_results(result, output, config):
    """Write only the three methods' scores, test predictions and settings."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    validation = result.leaderboard.loc[result.leaderboard.model.isin(MODEL_NAMES)].assign(split='validation')
    test = pd.concat([result.test_results[name].summary for name in MODEL_NAMES], ignore_index=True).assign(split='test')
    scores = pd.concat([validation, test], ignore_index=True)
    scores[['split', 'model', 'n_origins', 'n_predictions', 'mae', 'rmse']].to_csv(output / 'scores.csv', index=False)
    predictions = pd.concat([result.test_results[name].forecasts for name in MODEL_NAMES], ignore_index=True)
    predictions[['unique_id', 'ds', 'origin', 'lead', 'model', 'y', 'y_pred']].to_csv(output / 'predictions.csv', index=False)
    settings = {
        'methods': list(MODEL_NAMES), 'experiment': asdict(config),
        'boundaries': result.boundaries, 'inner_n_windows': result.inner_n_windows,
        'selected_model': result.selected_model,
        'selected_parameters': {name: result.fixed_models[name].get_params() for name in MODEL_NAMES},
        'inner_cv_mae': {name: logs[-1].inner_score for name, logs in result.tuning_logs.items() if logs},
    }
    (output / 'settings.json').write_text(
        json.dumps(settings, ensure_ascii=False, indent=2, default=_json_default), encoding='utf-8')
    return output




def print_summary(result, output):
    print('\nValidation comparison:')
    print(result.leaderboard.sort_values('mae').to_string(index=False))
    comparison = pd.concat([result.test_results[name].summary for name in MODEL_NAMES], ignore_index=True)
    print('\nTest comparison - three individual methods:')
    print(comparison.to_string(index=False))
    print('\nBoundaries:', result.boundaries)
    print('Inner windows:', result.inner_n_windows)
    print('Reports:', output.resolve())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO_ROOT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--num-samples', type=int, default=3, help='Native AutoRidge trial count only.')
    args = parser.parse_args()
    if args.num_samples < 1:
        parser.error('--num-samples must be positive')
    args.repo = args.repo.resolve()
    args.output = (args.output.resolve() if args.output is not None
                   else args.repo / 'homework' / 'task2_compare' / 'outputs')
    csv_path = args.repo / 'packages' / 'energy-expert' / 'dataset' / 'PVOD' / 'station00.csv'
    if not csv_path.is_file():
        parser.error('Cannot locate station00.csv; check --repo or script location.')
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f'Output path must be a new/empty directory: {args.output}')
    return args


def main():
    args = parse_args()
    configure_source_paths(args.repo)
    import numpy as np
    from eneygyexpert.pipeline import train_validation_test
    from model import build_models

    config = ExperimentConfig(num_samples=args.num_samples)
    random.seed(config.seed)
    np.random.seed(config.seed)
    print('Models:', ', '.join(MODEL_NAMES), flush=True)
    print('Chronological split: 60/20/20; h=96; step=96', flush=True)
    print(f'Ridge trials={config.num_samples}; SVR candidates={len(SVR_CANDIDATES)}', flush=True)
    print(f'SVR fit cap: {config.svr_max_train_points} points per series (28 days).', flush=True)
    print('All tuning uses outer training data only; no additional power clipping.', flush=True)
    result = train_validation_test(
        load_pvod(args.repo), build_models(config),
        h=config.h, step_size=config.step, seasonality=config.season_length,
        train_fraction=config.train_fraction,
        validation_fraction=config.validation_fraction,
        top_k=len(MODEL_NAMES),
    )
    output = save_results(result, args.output, config)
    print_summary(result, output)


if __name__ == '__main__':
    main()
