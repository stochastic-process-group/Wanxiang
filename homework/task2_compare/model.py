"""NWP-SVR features, frozen predictor and three-method construction."""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from eneygyexpert.data import KEY_COLUMNS
from eneygyexpert.window_models import ModelCapabilities
from eneygyexpert.rolling_models import create_model
from config import NWP_COLUMNS, SVR_CANDIDATES

FEATURE_NAMES = (*NWP_COLUMNS, 'clock_sin', 'clock_cos')


def make_features(frame):
    missing = set((*NWP_COLUMNS, 'ds')) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing NWP-SVR inputs: {sorted(missing)}')
    weather = frame[list(NWP_COLUMNS)].to_numpy(dtype=float)
    if np.isinf(weather).any():
        raise ValueError('NWP features contain infinity')
    times = pd.to_datetime(frame['ds'])
    phase = 2.0 * np.pi * (times.dt.hour * 60 + times.dt.minute) / 1440.0
    # Clock encodings are not solar-position estimates; timezone is not inferred.
    return np.column_stack((weather, np.sin(phase), np.cos(phase)))


def make_regressor(params):
    features_to_power = Pipeline([
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('feature_scaler', StandardScaler()),
        ('svr', SVR(**params, cache_size=256)),
    ])
    # Both X and y scalers are fitted only by fit() on the supplied past records.
    return TransformedTargetRegressor(
        regressor=features_to_power, transformer=StandardScaler()
    )

@dataclass
class SVRTuningDecision:
    origin: pd.Timestamp
    best_config: dict
    inner_score: float
    inner_n_windows: int
    inner_step_size: int
    max_train_points_per_series: int
    candidate_scores: list


class NWPSVRWindowModel:
    """One weather-to-power regressor per series, shared over all lead times.

    tune() sees only the outer training window. Validation/test coefficients
    are fitted once at the beginning of each evaluation interval, just as the
    original pipeline specifies, and remain frozen across its rolling origins.
    """
    fit_on_full_history = True
    future_covariate_cols = NWP_COLUMNS

    def __init__(self, candidates, *, max_train_points=2688, min_history=672,
                 alias='NWPSVR', params=None):
        if max_train_points < min_history:
            raise ValueError('SVR training cap must be at least min_history')
        self.alias = alias
        self.parameter_candidates = [dict(p) for p in candidates]
        if not self.parameter_candidates:
            raise ValueError('SVR requires at least one candidate')
        self.params = None if params is None else dict(params)
        self.max_train_points = max_train_points
        self.inner_n_windows = 3
        self.inner_step_size = 96
        self.inner_refit = True
        self.metric = 'mae'
        self.seasonality = 96
        self.selection_log = []
        self.capabilities = ModelCapabilities(
            uses_future_covariates=True,
            requires_future_covariates_in_history=True,
            required_future_covariate_cols=NWP_COLUMNS,
            min_history=min_history,
            tuning_mode='native' if params is None else 'fixed',
        )

    def minimum_training_history(self, h):
        return self.capabilities.min_history

    def get_params(self):
        return {
            'params': self.params,
            'candidates': self.parameter_candidates,
            'max_train_points_per_series': self.max_train_points,
            'nwp_columns': list(NWP_COLUMNS),
            'time_features': ['clock_sin', 'clock_cos'],
            'feature_scaling': 'train-fitted StandardScaler',
            'target_scaling': 'train-fitted StandardScaler',
        }

    def _fit_models(self, history, params):
        models = {}
        for uid, group in history.groupby('unique_id', sort=False):
            past = group.sort_values('ds').tail(self.max_train_points)
            if len(past) < self.capabilities.min_history:
                raise ValueError(f'Insufficient training records for {uid}')
            y = past['y'].to_numpy(dtype=float)
            if not np.isfinite(y).all():
                raise ValueError('Nonfinite training targets')
            model = make_regressor(params)
            model.fit(make_features(past), y)
            models[uid] = model
        return models

    def _score(self, truth, predicted, history):
        joined = truth[['unique_id', 'ds', 'y']].merge(
            predicted, on=list(KEY_COLUMNS), validate='one_to_one'
        )
        if len(joined) != len(truth):
            raise ValueError('Inner prediction keys differ from actuals')
        scores = []
        for uid, group in joined.groupby('unique_id', sort=False):
            error = group['y'].to_numpy() - group[self.alias].to_numpy()
            value = np.sqrt(np.mean(error ** 2)) if self.metric == 'rmse' else np.mean(np.abs(error))
            if self.metric == 'mase':
                y = history.loc[history.unique_id == uid].sort_values('ds').y.to_numpy()
                scale = np.abs(y[self.seasonality:] - y[:-self.seasonality]).mean()
                if not np.isfinite(scale) or scale <= 0:
                    raise ValueError('Invalid inner MASE scale')
                value /= scale
            scores.append(value)
        return float(np.mean(scores))

    def tune(self, window, freq):
        history = window.history.copy()
        dates = pd.DatetimeIndex(sorted(history.ds.unique()))
        h = len(window.future_covariates) // history.unique_id.nunique()
        step = self.inner_step_size or h
        count = self.inner_n_windows
        # Same last-target / origin placement as the original inner rolling CV.
        positions = [len(dates) - h - 1 - i * step for i in range(count - 1, -1, -1)]
        if not positions or min(positions) < self.capabilities.min_history - 1:
            raise ValueError('Insufficient history for the requested SVR inner windows')
        records = []
        for candidate_number, params in enumerate(self.parameter_candidates, start=1):
            losses = []
            print(f'SVR candidate {candidate_number}/{len(self.parameter_candidates)}: {params}', flush=True)
            for window_number, pos in enumerate(positions, start=1):
                origin = dates[pos]
                past = history.loc[history.ds <= origin]
                truth = history.loc[history.ds.isin(dates[pos + 1:pos + h + 1])]
                if len(truth) != h * history.unique_id.nunique():
                    raise ValueError('Incomplete SVR inner horizon')
                fitted = FittedNWPSVR(self, self._fit_models(past, params))
                predicted = fitted.predict_frame(truth[['unique_id', 'ds', *NWP_COLUMNS]])
                losses.append(self._score(truth, predicted, past))
                if window_number == 1 or window_number % 15 == 0 or window_number == count:
                    print(f'  SVR inner window {window_number}/{count}; running {self.metric}={np.mean(losses):.6f}', flush=True)
            score = float(np.mean(losses))
            if not np.isfinite(score):
                raise ValueError('Nonfinite SVR candidate score')
            records.append({'params': dict(params), 'score': score})
            print(f'SVR candidate complete: {self.metric}={score:.6f}', flush=True)
        best = min(records, key=lambda row: row['score'])
        self.selection_log.append(SVRTuningDecision(
            origin=window.origin, best_config=deepcopy(best['params']),
            inner_score=best['score'], inner_n_windows=count,
            inner_step_size=step, max_train_points_per_series=self.max_train_points,
            candidate_scores=records,
        ))
        print(f'SVR selected on training-internal CV: {best}', flush=True)
        return NWPSVRWindowModel(
            self.parameter_candidates, max_train_points=self.max_train_points,
            min_history=self.capabilities.min_history, alias=self.alias,
            params=best['params'],
        )

    def fit_frozen(self, window, freq):
        del freq
        if self.params is None:
            raise ValueError('Call tune() before freezing NWP-SVR')
        return FittedNWPSVR(self, self._fit_models(window.history, self.params))

    def forecast(self, window, freq):
        return self.fit_frozen(window, freq).forecast(window, freq)


class FittedNWPSVR:
    fit_on_full_history = True

    def __init__(self, source, models):
        self.source = source
        self.models = models
        self.alias = source.alias
        self.capabilities = ModelCapabilities(
            uses_future_covariates=True,
            requires_future_covariates_in_history=True,
            required_future_covariate_cols=NWP_COLUMNS,
            min_history=source.capabilities.min_history,
        )

    def predict_frame(self, future):
        output = future.loc[:, list(KEY_COLUMNS)].copy().reset_index(drop=True)
        predictions = np.empty(len(future), dtype=float)
        for uid in future.unique_id.unique():
            mask = future.unique_id.to_numpy() == uid
            if uid not in self.models:
                raise ValueError(f'Unknown series: {uid}')
            predictions[mask] = self.models[uid].predict(make_features(future.loc[mask]))
        if not np.isfinite(predictions).all():
            raise ValueError('NWP-SVR produced nonfinite predictions')
        output[self.alias] = predictions
        return output

    def forecast(self, window, freq):
        del freq
        # No fitting, measured future weather, future actuals, or cross-window state.
        return self.predict_frame(window.future_covariates)

def build_models(config):
    return [
        create_model('SeasonalNaive', h=config.h, season_length=config.season_length),
        create_model(
            'AutoRidge', h=config.h, season_length=config.season_length,
            context_length=config.context, num_samples=config.num_samples,
        ),
        NWPSVRWindowModel(
            SVR_CANDIDATES, max_train_points=config.svr_max_train_points,
            min_history=config.context,
        ),
    ]
