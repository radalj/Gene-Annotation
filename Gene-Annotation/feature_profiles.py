"""Strict feature selection for the SCREEN workflow without PCA."""

import numpy as np
from pathlib import Path

import config


def profile_output_path(path, profile):
    path = Path(path)
    return path / 'screen' if profile == 'screen' else path


def screen_columns(available):
    columns = list(config.SCREEN_NUMERICAL_COLS)
    missing = [name for name in columns if name not in available]
    if missing:
        raise ValueError(f'Missing configured SCREEN features: {missing}')
    return columns


def numeric_features(frame, columns, dtype=np.float32):
    import pandas as pd

    values = frame.loc[:, columns].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=dtype)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def read_profile_parquet(filepath, profile, columns=None, scaler=None):
    import pandas as pd

    if profile != 'screen':
        return pd.read_parquet(filepath, columns=columns)
    features = list(config.SCREEN_NUMERICAL_COLS)
    frame = pd.read_parquet(filepath, columns=['Ref', *features])
    values = numeric_features(frame, features)
    if scaler is not None:
        values = scaler.transform(values).astype(np.float32)
    frame[features] = pd.DataFrame(values, columns=features, index=frame.index)
    return frame


def validate_screen_checkpoint(checkpoint):
    specification = checkpoint.get('model_specification', {})
    columns = checkpoint.get('numerical_cols')
    if specification.get('feature_profile') != 'screen':
        raise ValueError('SCREEN prediction requires a checkpoint trained with --feature-profile screen')
    if specification.get('feature_mode') != 'numeric_columns':
        raise ValueError('SCREEN prediction requires a model trained without PCA')
    if columns != list(config.SCREEN_NUMERICAL_COLS):
        raise ValueError('Checkpoint features differ from the configured SCREEN feature list; retrain the codebook')
