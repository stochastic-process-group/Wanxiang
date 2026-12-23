"""Shared settings for the NWP-SVR comparison; importing this file does not run experiments."""
from dataclasses import dataclass
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_NAMES = ('SeasonalNaive', 'AutoRidge', 'NWPSVR')
# Absolute diagnostic tolerance in source power units; not physical clipping.
NEGATIVE_POWER_TOLERANCE = 1e-10
NWP_COLUMNS = (
    'nwp_globalirrad', 'nwp_directirrad', 'nwp_temperature', 'nwp_humidity',
)
# epsilon is in standardized target units. These six candidates are fixed in advance.
SVR_CANDIDATES = tuple(
    {'C': c, 'gamma': gamma, 'epsilon': 0.05, 'kernel': 'rbf'}
    for c in (1.0, 10.0, 100.0)
    for gamma in ('scale', 0.1)
)


@dataclass(frozen=True)
class ExperimentConfig:
    h: int = 96
    step: int = 96
    context: int = 672
    season_length: int = 96
    num_samples: int = 3  # Original AutoRidge search budget only.
    train_fraction: float = 0.6
    validation_fraction: float = 0.2
    seed: int = 42
    svr_max_train_points: int = 2688  # 28 days at 15-minute resolution per series.


def configure_source_paths(repo):
    package = Path(repo) / 'packages' / 'energy-expert'
    sys.path.insert(0, str(package))
    sys.path.insert(0, str(package / 'examples'))




def load_pvod(repo):
    """Deduplicate and retain the last continuous segment via the original loader."""
    from eneygyexpert.data import ForecastData
    from pvod_split_pipeline import load_station

    csv_path = repo / 'packages' / 'energy-expert' / 'dataset' / 'PVOD' / 'station00.csv'
    frame = load_station(str(csv_path))
    frame['unique_id'] = 'PVOD'
    historical = tuple(c for c in frame if c.startswith('lmd_'))
    future = tuple(c for c in frame if c.startswith('nwp_'))
    return ForecastData(
        frame,
        '15min',
        historical_covariate_cols=historical + future,
        future_covariate_cols=future,
        future_covariates=frame[['unique_id', 'ds', *future]] if future else None,
    )
