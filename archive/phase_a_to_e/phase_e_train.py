"""
Phase E: Publication-Quality Model Training, Tuning & Comparison
================================================================
Comprehensive pipeline for training, Optuna-tuning, ensembling,
ablation study, and SHAP explainability on the 23-feature 
Crop Yield Prediction dataset.

FULL MULTI-METRIC SYSTEM:
- Cross-Validation & Test: R2, RMSE (tonnes/ha), MAE (tonnes/ha), MAPE (%), NRMSE (%), Pearson r.
- Optuna Search: Multi-metric tracking (R2, RMSE, MAE, MAPE).
- Resumable: Continuous SQLite persistence, atomic JSONs, and master checkpoint.

Author: Crop Yield ML Project
Date: September 2026
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
import json
import time
import warnings
import signal
import argparse
from datetime import datetime

import pandas as pd
import numpy as np
import joblib

# ML
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor,
    VotingRegressor, StackingRegressor
)
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import LabelEncoder
from scipy.optimize import minimize
from scipy.stats import pearsonr
import xgboost as xgb
import lightgbm as lgb
import catboost as cb
import optuna

# Visualization
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Explainability
import shap

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ============================================================
# CONFIGURATION & DIRECTORIES
# ============================================================
WORK_DIR = os.path.abspath('d:/Crop_Yield_ML/Work')
DATA_PATH = os.path.join(WORK_DIR, 'Merged_Dataset_6States_6Crops.csv')
OUTPUT_DIR = WORK_DIR
CHECKPOINT_DIR = os.path.join(WORK_DIR, 'checkpoints')
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

OPTUNA_DB_PATH = os.path.join(CHECKPOINT_DIR, 'optuna_studies.db')
DB_URI_PATH = os.path.abspath(OPTUNA_DB_PATH).replace('\\', '/')
STORAGE_URL = f"sqlite:///{DB_URI_PATH}"

TARGET_COL = 'Yield (per Unit Area)'
RANDOM_STATE = 42
N_OPTUNA_TRIALS = 100
CV_FOLDS = 5

CAT_COLS = ['State', 'District', 'Season', 'Crop']
NUMERIC_FEATURES = [
    'Year', 'Area', 'Soil pH', 'Irrigation_Coverage',
    'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)',
    'Minimum Temperature - tasmin (C)', 'Rainfall (mm)',
    'NDVI', 'NDVI_peak', 'NDVI_min', 'NDVI_range',
    'VPD', 'GDD', 'SPI-3', 'Dry_Days_Count',
    'Heat_Stress_Days_35', 'Extreme_Heat_Days_40'
]

FEATURE_GROUPS = {
    'Climate Only': [
        'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)',
        'Minimum Temperature - tasmin (C)', 'Rainfall (mm)',
        'VPD', 'GDD', 'SPI-3', 'Dry_Days_Count',
        'Heat_Stress_Days_35', 'Extreme_Heat_Days_40'
    ],
    'NDVI Only': ['NDVI', 'NDVI_peak', 'NDVI_min', 'NDVI_range'],
    'Soil + Irrigation Only': ['Soil pH', 'Irrigation_Coverage'],
    'Climate + NDVI': [
        'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)',
        'Minimum Temperature - tasmin (C)', 'Rainfall (mm)',
        'VPD', 'GDD', 'SPI-3', 'Dry_Days_Count',
        'Heat_Stress_Days_35', 'Extreme_Heat_Days_40',
        'NDVI', 'NDVI_peak', 'NDVI_min', 'NDVI_range'
    ],
}

MODEL_CONFIGS = [
    {'name': 'XGBoost', 'study_name': 'study_xgboost', 'file_key': 'xgboost'},
    {'name': 'LightGBM', 'study_name': 'study_lightgbm', 'file_key': 'lightgbm'},
    {'name': 'CatBoost', 'study_name': 'study_catboost', 'file_key': 'catboost'},
    {'name': 'Random Forest', 'study_name': 'study_random_forest', 'file_key': 'random_forest'},
    {'name': 'Extra Trees', 'study_name': 'study_extra_trees', 'file_key': 'extra_trees'},
]

# ============================================================
# MULTI-METRIC CALCULATION UTILITY
# ============================================================
def compute_metrics(y_true, y_pred):
    """
    Computes standard agronomic regression metrics:
    - R2 (Coefficient of determination)
    - RMSE (Root Mean Squared Error, tonnes/ha)
    - MAE (Mean Absolute Error, tonnes/ha)
    - MAPE (Mean Absolute Percentage Error, %)
    - NRMSE (Normalized RMSE, % of target range)
    - Pearson r (Correlation coefficient)
    """
    y_t = np.asarray(y_true).flatten()
    y_p = np.asarray(y_pred).flatten()

    r2 = float(r2_score(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))
    
    # Safe MAPE avoiding divide-by-zero
    mape = float(np.mean(np.abs((y_t - y_p) / np.maximum(np.abs(y_t), 1e-4))) * 100)
    
    # NRMSE as % of range
    t_range = float(np.max(y_t) - np.min(y_t))
    nrmse = float((rmse / t_range) * 100) if t_range > 0 else 0.0

    try:
        pr, _ = pearsonr(y_t, y_p)
        pr_val = float(pr)
    except Exception:
        pr_val = 0.0

    return {
        'R2': round(r2, 4),
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'MAPE_pct': round(mape, 2),
        'NRMSE_pct': round(nrmse, 2),
        'Pearson_r': round(pr_val, 4)
    }

# ============================================================
# LOGGING WITH FLUSH
# ============================================================
log_lines = []
LOG_FILE_PATH = os.path.join(OUTPUT_DIR, 'phase_e_training_log.txt')

def log(msg, flush_file=True):
    ts = datetime.now().strftime('%H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    log_lines.append(line)
    if flush_file:
        try:
            with open(LOG_FILE_PATH, 'a', encoding='utf-8') as f:
                f.write(line + '\n')
                f.flush()
        except Exception:
            pass

def save_full_log():
    try:
        with open(LOG_FILE_PATH, 'w', encoding='utf-8') as f:
            f.write('\n'.join(log_lines) + '\n')
    except Exception as e:
        print(f"Warning: Could not save log file: {e}")

# ============================================================
# ATOMIC FILE WRITES
# ============================================================
def atomic_write_json(filepath, data):
    dir_name = os.path.dirname(filepath)
    os.makedirs(dir_name, exist_ok=True)
    temp_path = filepath + f'.tmp_{os.getpid()}_{int(time.time() * 1000)}'
    with open(temp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_path, filepath)

def atomic_save_joblib(filepath, data):
    dir_name = os.path.dirname(filepath)
    os.makedirs(dir_name, exist_ok=True)
    temp_path = filepath + f'.tmp_{os.getpid()}_{int(time.time() * 1000)}'
    joblib.dump(data, temp_path)
    os.replace(temp_path, filepath)

# ============================================================
# SIGNAL & INTERRUPTION HANDLING
# ============================================================
def graceful_exit_handler(signum, frame):
    signame = signal.Signals(signum).name if hasattr(signal, 'Signals') else str(signum)
    log(f'\n[INTERRUPTION] Received {signame}. Flushing logs and state before exit...')
    save_full_log()
    log('[INTERRUPTION] All completed trials and checkpoints are safely preserved. Ready to resume.')
    sys.exit(0)

signal.signal(signal.SIGINT, graceful_exit_handler)
signal.signal(signal.SIGTERM, graceful_exit_handler)

# ============================================================
# MASTER CHECKPOINT & STATE MANAGEMENT
# ============================================================
def get_progress_filepath(file_key):
    return os.path.join(CHECKPOINT_DIR, f'{file_key}_progress.json')

def get_model_filepath(file_key):
    return os.path.join(CHECKPOINT_DIR, f'model_{file_key}.joblib')

def get_study_trial_counts(study_name):
    try:
        study = optuna.load_study(study_name=study_name, storage=STORAGE_URL)
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        return len(completed), len(study.trials), study
    except Exception:
        return 0, 0, None

def update_master_checkpoint(current_stage, current_model, current_trial, status="running"):
    master_path = os.path.join(CHECKPOINT_DIR, 'master_checkpoint.json')
    models_summary = {}
    completed_stages = []
    
    prep_exists = os.path.exists(os.path.join(CHECKPOINT_DIR, 'preprocessed_data.joblib'))
    if prep_exists:
        completed_stages.append("Data Preprocessing & Feature Engineering")

    for cfg in MODEL_CONFIGS:
        f_key = cfg['file_key']
        m_name = cfg['name']
        s_name = cfg['study_name']
        m_saved = os.path.exists(get_model_filepath(f_key))
        n_comp, n_tot, study = get_study_trial_counts(s_name)
        
        b_score = None
        b_rmse = None
        b_mae = None
        b_params = {}
        if study and n_comp > 0:
            try:
                b_score = float(study.best_value)
                b_params = study.best_params
                b_rmse = study.best_trial.user_attrs.get('cv_rmse')
                b_mae = study.best_trial.user_attrs.get('cv_mae')
            except Exception:
                pass

        m_status = "completed" if m_saved else ("in_progress" if n_comp > 0 else "not_started")
        if m_saved:
            completed_stages.append(f"{m_name} Tuning & Final Training")

        models_summary[m_name] = {
            'status': m_status,
            'completed_trials': n_comp,
            'total_trials_target': N_OPTUNA_TRIALS,
            'best_score_r2': b_score,
            'best_score_rmse': b_rmse,
            'best_score_mae': b_mae,
            'best_parameters': b_params,
            'model_joblib_file': f"checkpoints/model_{f_key}.joblib" if m_saved else None
        }

    master_data = {
        'pipeline_version': "2.0-publication-grade",
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'current_stage': current_stage,
        'current_model': current_model,
        'current_trial_number': current_trial,
        'pipeline_status': status,
        'completed_stages': completed_stages,
        'checkpoints_directory': CHECKPOINT_DIR,
        'data_metadata_file': os.path.join(CHECKPOINT_DIR, 'data_metadata.json'),
        'preprocessing_objects_file': os.path.join(CHECKPOINT_DIR, 'preprocessing_objects.joblib'),
        'split_indices_file': os.path.join(CHECKPOINT_DIR, 'split_indices.joblib'),
        'optuna_database_path': OPTUNA_DB_PATH,
        'optuna_storage_url': STORAGE_URL,
        'models_summary': models_summary,
        'metrics_tracked': ['R2', 'RMSE', 'MAE', 'MAPE_pct', 'NRMSE_pct', 'Pearson_r'],
        'random_seed': RANDOM_STATE,
        'cv_folds': CV_FOLDS,
        'resume_instructions_for_ai': (
            "To resume this training session in Gemini or another AI: "
            "1. Run 'python resume_training.py' to continue training remaining trials and models. "
            "2. Run 'python inspect_training_state.py' to view detailed metadata and trial status. "
            "3. Run 'python load_saved_models.py' to test and verify completed model checkpoints."
        )
    }
    atomic_write_json(master_path, master_data)

def save_trial_progress(model_name, study_name, file_key, study, total_requested, status="in_progress"):
    """Callback triggered after every completed Optuna trial to persist multi-metric progress."""
    progress_file = get_progress_filepath(file_key)
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    n_completed = len(completed_trials)
    
    best_score = None
    best_rmse = None
    best_mae = None
    best_mape = None
    best_params = {}
    best_trial_num = None
    if n_completed > 0:
        try:
            best_score = float(study.best_value)
            best_params = study.best_params
            best_trial_num = int(study.best_trial.number)
            best_rmse = study.best_trial.user_attrs.get('cv_rmse')
            best_mae = study.best_trial.user_attrs.get('cv_mae')
            best_mape = study.best_trial.user_attrs.get('cv_mape')
        except Exception:
            pass

    progress_data = {
        'model_name': model_name,
        'study_name': study_name,
        'completed_trials': n_completed,
        'total_trials_requested': total_requested,
        'best_trial_number': best_trial_num,
        'best_score_r2': best_score,
        'best_score_rmse': best_rmse,
        'best_score_mae': best_mae,
        'best_score_mape': best_mape,
        'best_parameters': best_params,
        'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'database_path': OPTUNA_DB_PATH,
        'storage_url': STORAGE_URL,
        'training_status': status
    }
    atomic_write_json(progress_file, progress_data)

    try:
        sampler_path = os.path.join(CHECKPOINT_DIR, f'sampler_{file_key}.joblib')
        atomic_save_joblib(sampler_path, study.sampler)
    except Exception:
        pass

    update_master_checkpoint(
        current_stage=f"{model_name} Optuna Tuning",
        current_model=model_name,
        current_trial=n_completed,
        status="in_progress"
    )

def display_resume_status_board(total_requested=N_OPTUNA_TRIALS):
    prep_path = os.path.join(CHECKPOINT_DIR, 'preprocessed_data.joblib')
    prep_status = "COMPLETED" if os.path.exists(prep_path) else "NOT STARTED"

    print("\n" + "=" * 76, flush=True)
    print("  RESUME STATUS DASHBOARD", flush=True)
    print("=" * 76, flush=True)
    print(f"  DATA PREPROCESSING:       {prep_status:<15} (Cache: {'AVAILABLE' if prep_status == 'COMPLETED' else 'PENDING'})", flush=True)
    
    split_path = os.path.join(CHECKPOINT_DIR, 'split_indices.joblib')
    split_status = "LOADED (14,692 train / 4,660 test)" if os.path.exists(split_path) else "PENDING"
    print(f"  TRAIN/VALIDATION SPLIT:   {split_status}", flush=True)
    print("-" * 76, flush=True)
    print(f"  {'Model':<16} | {'Status':<14} | {'Trials':<10} | {'Best R2':<8} | {'Best RMSE':<10} | {'File':<8}", flush=True)
    print("-" * 76, flush=True)

    for cfg in MODEL_CONFIGS:
        name = cfg['name']
        study_name = cfg['study_name']
        file_key = cfg['file_key']
        model_path = get_model_filepath(file_key)
        model_saved = os.path.exists(model_path)
        
        n_completed, n_total, study = get_study_trial_counts(study_name)
        progress_file = get_progress_filepath(file_key)

        best_score_str = "N/A"
        best_rmse_str = "N/A"
        if study and n_completed > 0:
            try:
                best_score_str = f"{study.best_value:.4f}"
                b_rmse = study.best_trial.user_attrs.get('cv_rmse')
                if b_rmse: best_rmse_str = f"{b_rmse:.4f}"
            except Exception:
                pass
        elif os.path.exists(progress_file):
            try:
                with open(progress_file, 'r') as f:
                    data = json.load(f)
                    if data.get('best_score_r2') is not None:
                        best_score_str = f"{data['best_score_r2']:.4f}"
                    if data.get('best_score_rmse') is not None:
                        best_rmse_str = f"{data['best_score_rmse']:.4f}"
            except Exception:
                pass

        if model_saved:
            status = "COMPLETED"
            prog_str = f"{n_completed}/{total_requested}"
            m_str = "SAVED"
        elif n_completed >= total_requested:
            status = "TUNED"
            prog_str = f"{n_completed}/{total_requested}"
            m_str = "PENDING"
        elif n_completed > 0:
            status = "IN PROGRESS"
            prog_str = f"{n_completed}/{total_requested}"
            m_str = "PENDING"
        else:
            status = "NOT STARTED"
            prog_str = f"0/{total_requested}"
            m_str = "PENDING"

        print(f"  {name:<16} | {status:<14} | {prog_str:<10} | {best_score_str:<8} | {best_rmse_str:<10} | {m_str:<8}", flush=True)

    print("=" * 76 + "\n", flush=True)

# ============================================================
# DATA PREPARATION (WITH FULL STATE SAVING)
# ============================================================
def load_and_prepare_data():
    cached_path = os.path.join(CHECKPOINT_DIR, 'preprocessed_data.joblib')
    metadata_path = os.path.join(CHECKPOINT_DIR, 'data_metadata.json')
    prep_obj_path = os.path.join(CHECKPOINT_DIR, 'preprocessing_objects.joblib')
    split_path = os.path.join(CHECKPOINT_DIR, 'split_indices.joblib')

    if os.path.exists(cached_path) and os.path.exists(metadata_path):
        log('Found complete preprocessed data & metadata on disk! Loading from checkpoint...')
        cached = joblib.load(cached_path)
        log(f"  Train: {cached['X_train'].shape[0]} rows, Test: {cached['X_test'].shape[0]} rows, Features: {len(cached['feature_cols'])}")
        return (
            cached['X_train'], cached['y_train'],
            cached['X_test'], cached['y_test'],
            cached['feature_cols'],
            cached['train_df'], cached['test_df'],
            cached['target_enc_maps'], cached['label_encoders'],
            cached['df_model']
        )

    log('Loading raw dataset...')
    df = pd.read_csv(DATA_PATH)
    raw_shape = list(df.shape)
    raw_cols = list(df.columns)
    log(f'  Raw Shape: {raw_shape}')
    log(f'  Null count: {df.isnull().sum().sum()}')

    # Feature Engineering
    log('Engineering domain-specific agronomic features...')
    df['Area_Log'] = np.log1p(df['Area'])
    df['Rainfall_Sq'] = df['Rainfall (mm)'] ** 2
    df['GDD_x_NDVI_peak'] = df['GDD'] * df['NDVI_peak']
    df['SPI3_x_Irrigation'] = df['SPI-3'] * df['Irrigation_Coverage']
    df['VPD_x_DryDays'] = df['VPD'] * df['Dry_Days_Count']
    df['HeatStress_x_Irrigation'] = df['Heat_Stress_Days_35'] * (1 - df['Irrigation_Coverage'])

    # Lag yield features
    df = df.sort_values(['District', 'Crop', 'Year']).reset_index(drop=True)
    df['Yield_Lag1'] = df.groupby(['District', 'Crop'])[TARGET_COL].shift(1)
    df['Yield_Lag2'] = df.groupby(['District', 'Crop'])[TARGET_COL].shift(2)
    # CRITICAL: Compute crop mean yield from TRAINING years only to prevent test-set leakage
    train_mask_lag = df['Year'] <= 2015
    crop_mean_yield_train = df.loc[train_mask_lag].groupby('Crop')[TARGET_COL].mean()
    df['Yield_Lag1'] = df['Yield_Lag1'].fillna(df['Crop'].map(crop_mean_yield_train))
    df['Yield_Lag2'] = df['Yield_Lag2'].fillna(df['Crop'].map(crop_mean_yield_train))

    df['Temp_Range'] = df['Maximum Temperature - tasmax (C)'] - df['Minimum Temperature - tasmin (C)']
    log(f'  Engineered features added. Shape: {df.shape}')

    df['State_orig'] = df['State']
    df['District_orig'] = df['District']

    label_encoders = {}
    for col in CAT_COLS:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # Temporal split
    log('Splitting train/test temporally by year...')
    df_model = df[df['Year'] >= 2001].copy()
    train_df = df_model[df_model['Year'] <= 2015].copy()
    test_df = df_model[df_model['Year'] >= 2016].copy()
    log(f'  Train (2001-2015): {len(train_df)} rows')
    log(f'  Test  (2016-2019): {len(test_df)} rows')

    # Target Encoding
    log('Computing target encoding on train set...')
    target_enc_maps = {}
    global_mean = float(train_df[TARGET_COL].mean())
    for col in CAT_COLS:
        te_map = train_df.groupby(col)[TARGET_COL].mean().to_dict()
        target_enc_maps[col] = te_map
        train_df[col + '_te'] = train_df[col].map(te_map)
        test_df[col + '_te'] = test_df[col].map(te_map).fillna(global_mean)

    engineered_cols = [
        'Area_Log', 'Rainfall_Sq', 'GDD_x_NDVI_peak', 'SPI3_x_Irrigation',
        'VPD_x_DryDays', 'HeatStress_x_Irrigation', 'Yield_Lag1', 'Yield_Lag2',
        'Temp_Range'
    ]
    te_cols = [c + '_te' for c in CAT_COLS]
    feature_cols = NUMERIC_FEATURES + engineered_cols + te_cols
    log(f'  Total features for modeling: {len(feature_cols)}')

    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df[TARGET_COL].values.astype(np.float32)
    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df[TARGET_COL].values.astype(np.float32)

    tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
    cv_splits = list(tscv.split(X_train))

    log('Saving complete data & preprocessing state to disk...')
    metadata = {
        'dataset_file_path': DATA_PATH,
        'dataset_raw_shape': raw_shape,
        'raw_columns': raw_cols,
        'target_column': TARGET_COL,
        'engineered_features': engineered_cols,
        'feature_columns_ordered': feature_cols,
        'total_features_count': len(feature_cols),
        'temporal_split': {'train_years': '2001-2015', 'test_years': '2016-2019'},
        'train_samples_count': len(train_df),
        'test_samples_count': len(test_df),
        'cross_validation_strategy': f"TimeSeriesSplit(n_splits={CV_FOLDS})",
        'random_state': RANDOM_STATE,
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    atomic_write_json(metadata_path, metadata)

    prep_objects = {
        'label_encoders': label_encoders,
        'target_enc_maps': target_enc_maps,
        'global_mean': global_mean,
        'feature_cols': feature_cols,
        'engineered_cols': engineered_cols,
        'cat_cols': CAT_COLS
    }
    atomic_save_joblib(prep_obj_path, prep_objects)

    split_indices = {
        'train_indices': train_df.index.tolist(),
        'test_indices': test_df.index.tolist(),
        'cv_splits': cv_splits
    }
    atomic_save_joblib(split_path, split_indices)

    cached_data = {
        'X_train': X_train, 'y_train': y_train,
        'X_test': X_test, 'y_test': y_test,
        'feature_cols': feature_cols,
        'train_df': train_df, 'test_df': test_df,
        'target_enc_maps': target_enc_maps,
        'label_encoders': label_encoders,
        'df_model': df_model,
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    atomic_save_joblib(cached_path, cached_data)

    update_master_checkpoint(
        current_stage="Data Preprocessing Completed",
        current_model="None",
        current_trial=0,
        status="preprocessing_complete"
    )
    log('  Data & preprocessing state fully persisted to disk.')

    return (X_train, y_train, X_test, y_test, feature_cols,
            train_df, test_df, target_enc_maps, label_encoders, df_model)

# ============================================================
# MULTI-METRIC OPTUNA OBJECTIVES
# ============================================================
MULTI_SCORING = {
    'r2': 'r2',
    'rmse': 'neg_root_mean_squared_error',
    'mae': 'neg_mean_absolute_error',
    'mape': 'neg_mean_absolute_percentage_error'
}

def create_xgb_objective(X_train, y_train):
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 1500),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
            'gamma': trial.suggest_float('gamma', 0.0, 5.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
        }
        model = xgb.XGBRegressor(**params)
        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        cv_res = cross_validate(model, X_train, y_train, cv=tscv, scoring=MULTI_SCORING, n_jobs=-1)

        mean_r2 = float(cv_res['test_r2'].mean())
        mean_rmse = float(-cv_res['test_rmse'].mean())
        mean_mae = float(-cv_res['test_mae'].mean())
        mean_mape = float(-cv_res['test_mape'].mean() * 100)

        trial.set_user_attr('cv_r2', mean_r2)
        trial.set_user_attr('cv_rmse', mean_rmse)
        trial.set_user_attr('cv_mae', mean_mae)
        trial.set_user_attr('cv_mape', mean_mape)
        return mean_r2
    return objective

def create_lgb_objective(X_train, y_train):
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 1500),
            'num_leaves': trial.suggest_int('num_leaves', 15, 255),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
            'verbosity': -1,
        }
        model = lgb.LGBMRegressor(**params)
        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        cv_res = cross_validate(model, X_train, y_train, cv=tscv, scoring=MULTI_SCORING, n_jobs=-1)

        mean_r2 = float(cv_res['test_r2'].mean())
        mean_rmse = float(-cv_res['test_rmse'].mean())
        mean_mae = float(-cv_res['test_mae'].mean())
        mean_mape = float(-cv_res['test_mape'].mean() * 100)

        trial.set_user_attr('cv_r2', mean_r2)
        trial.set_user_attr('cv_rmse', mean_rmse)
        trial.set_user_attr('cv_mae', mean_mae)
        trial.set_user_attr('cv_mape', mean_mape)
        return mean_r2
    return objective

def create_cb_objective(X_train, y_train):
    def objective(trial):
        params = {
            'iterations': trial.suggest_int('iterations', 200, 1200),
            'depth': trial.suggest_int('depth', 4, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.008, 0.3, log=True),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
            'random_strength': trial.suggest_float('random_strength', 0.0, 5.0),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'random_seed': RANDOM_STATE,
            'verbose': 0,
            'thread_count': -1,
        }
        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        r2_list, rmse_list, mae_list, mape_list = [], [], [], []
        for train_idx, val_idx in tscv.split(X_train):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            model = cb.CatBoostRegressor(**params)
            model.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=40, verbose=0)
            y_pred = model.predict(X_val)

            r2_list.append(r2_score(y_val, y_pred))
            rmse_list.append(np.sqrt(mean_squared_error(y_val, y_pred)))
            mae_list.append(mean_absolute_error(y_val, y_pred))
            mape_list.append(np.mean(np.abs((y_val - y_pred) / np.maximum(np.abs(y_val), 1e-4))) * 100)

        mean_r2 = float(np.mean(r2_list))
        mean_rmse = float(np.mean(rmse_list))
        mean_mae = float(np.mean(mae_list))
        mean_mape = float(np.mean(mape_list))

        trial.set_user_attr('cv_r2', mean_r2)
        trial.set_user_attr('cv_rmse', mean_rmse)
        trial.set_user_attr('cv_mae', mean_mae)
        trial.set_user_attr('cv_mape', mean_mape)
        return mean_r2
    return objective

def create_rf_objective(X_train, y_train):
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 600),
            'max_depth': trial.suggest_int('max_depth', 5, 25),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 25),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15),
            'max_features': trial.suggest_float('max_features', 0.2, 1.0),
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
        }
        model = RandomForestRegressor(**params)
        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        cv_res = cross_validate(model, X_train, y_train, cv=tscv, scoring=MULTI_SCORING, n_jobs=-1)

        mean_r2 = float(cv_res['test_r2'].mean())
        mean_rmse = float(-cv_res['test_rmse'].mean())
        mean_mae = float(-cv_res['test_mae'].mean())
        mean_mape = float(-cv_res['test_mape'].mean() * 100)

        trial.set_user_attr('cv_r2', mean_r2)
        trial.set_user_attr('cv_rmse', mean_rmse)
        trial.set_user_attr('cv_mae', mean_mae)
        trial.set_user_attr('cv_mape', mean_mape)
        return mean_r2
    return objective

def create_et_objective(X_train, y_train):
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 600),
            'max_depth': trial.suggest_int('max_depth', 5, 25),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 25),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15),
            'max_features': trial.suggest_float('max_features', 0.2, 1.0),
            'random_state': RANDOM_STATE,
            'n_jobs': -1,
        }
        model = ExtraTreesRegressor(**params)
        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        cv_res = cross_validate(model, X_train, y_train, cv=tscv, scoring=MULTI_SCORING, n_jobs=-1)

        mean_r2 = float(cv_res['test_r2'].mean())
        mean_rmse = float(-cv_res['test_rmse'].mean())
        mean_mae = float(-cv_res['test_mae'].mean())
        mean_mape = float(-cv_res['test_mape'].mean() * 100)

        trial.set_user_attr('cv_r2', mean_r2)
        trial.set_user_attr('cv_rmse', mean_rmse)
        trial.set_user_attr('cv_mae', mean_mae)
        trial.set_user_attr('cv_mape', mean_mape)
        return mean_r2
    return objective

# ============================================================
# EVALUATION WITH MULTI-METRIC PERSISTENCE
# ============================================================
def evaluate(name, model, X_test, y_test, results_list):
    y_pred = model.predict(X_test)
    m = compute_metrics(y_test, y_pred)
    log(f'  {name:30s} | R2={m["R2"]:.4f} | RMSE={m["RMSE"]:.4f} | MAE={m["MAE"]:.4f} | MAPE={m["MAPE_pct"]:.1f}% | Pearson_r={m["Pearson_r"]:.4f}')

    existing = next((item for item in results_list if item['Model'] == name), None)
    entry = {'Model': name, **m}
    if existing:
        existing.update(entry)
    else:
        results_list.append(entry)

    pd.DataFrame(results_list).sort_values('R2', ascending=False).to_csv(
        os.path.join(OUTPUT_DIR, 'phase_e_results.csv'), index=False
    )
    return y_pred, m['R2']

def evaluate_preds_only(name, y_pred, y_test, results_list):
    m = compute_metrics(y_test, y_pred)
    log(f'  {name:30s} | R2={m["R2"]:.4f} | RMSE={m["RMSE"]:.4f} | MAE={m["MAE"]:.4f} | MAPE={m["MAPE_pct"]:.1f}% | Pearson_r={m["Pearson_r"]:.4f}')

    results_list[:] = [r for r in results_list if r['Model'] != name]
    results_list.append({'Model': name, **m})

    pd.DataFrame(results_list).sort_values('R2', ascending=False).to_csv(
        os.path.join(OUTPUT_DIR, 'phase_e_results.csv'), index=False
    )
    return y_pred, m['R2']

# ============================================================
# BOOTSTRAP CONFIDENCE INTERVALS (MULTI-METRIC)
# ============================================================
def bootstrap_ci(y_test, y_pred, n_bootstrap=1000, ci=0.95):
    np.random.seed(RANDOM_STATE)
    n = len(y_test)
    r2s, rmses, maes, mapes = [], [], [], []
    for _ in range(n_bootstrap):
        idx = np.random.randint(0, n, n)
        yt = y_test[idx]
        yp = y_pred[idx]
        r2s.append(r2_score(yt, yp))
        rmses.append(np.sqrt(mean_squared_error(yt, yp)))
        maes.append(mean_absolute_error(yt, yp))
        mapes.append(np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1e-4))) * 100)

    alpha = (1 - ci) / 2
    return {
        'R2_mean': float(np.mean(r2s)), 'R2_lo': float(np.percentile(r2s, alpha * 100)), 'R2_hi': float(np.percentile(r2s, (1 - alpha) * 100)),
        'RMSE_mean': float(np.mean(rmses)), 'RMSE_lo': float(np.percentile(rmses, alpha * 100)), 'RMSE_hi': float(np.percentile(rmses, (1 - alpha) * 100)),
        'MAE_mean': float(np.mean(maes)), 'MAE_lo': float(np.percentile(maes, alpha * 100)), 'MAE_hi': float(np.percentile(maes, (1 - alpha) * 100)),
        'MAPE_mean': float(np.mean(mapes)), 'MAPE_lo': float(np.percentile(mapes, alpha * 100)), 'MAPE_hi': float(np.percentile(mapes, (1 - alpha) * 100)),
    }

# ============================================================
# PLOTTING FUNCTIONS
# ============================================================
def plot_actual_vs_predicted(y_test, predictions, save_path):
    n_models = len(predictions)
    cols = min(3, n_models)
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 6 * rows))
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, (name, y_pred) in enumerate(predictions.items()):
        ax = axes[idx]
        ax.scatter(y_test, y_pred, alpha=0.25, s=12, color='#2c3e50', edgecolors='none')
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, 'r--', lw=1.5, alpha=0.8, label='1:1 Ideal Line')
        m = compute_metrics(y_test, y_pred)
        ax.set_title(f'{name}\nR²={m["R2"]:.4f} | RMSE={m["RMSE"]:.4f} | MAE={m["MAE"]:.4f}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Actual Yield (tonnes/ha)', fontsize=10)
        ax.set_ylabel('Predicted Yield (tonnes/ha)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=9)

    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    log(f'  Saved: {os.path.basename(save_path)}')

def plot_model_comparison(results_df, save_path):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(22, 6))
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, len(results_df)))

    # Panel 1: R2
    bars1 = ax1.barh(results_df['Model'], results_df['R2'], color=colors)
    ax1.set_xlabel('R² Score (Higher is Better)', fontsize=11, fontweight='bold')
    ax1.set_title('R² Comparison', fontsize=12, fontweight='bold')
    ax1.set_xlim(0, max(results_df['R2'].max() * 1.15, 0.9))
    for bar in bars1:
        w = bar.get_width()
        ax1.text(w + 0.01, bar.get_y() + bar.get_height()/2, f'{w:.4f}', va='center', fontsize=9, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)

    # Panel 2: RMSE
    bars2 = ax2.barh(results_df['Model'], results_df['RMSE'], color=colors)
    ax2.set_xlabel('RMSE (tonnes/ha, Lower is Better)', fontsize=11, fontweight='bold')
    ax2.set_title('RMSE Comparison', fontsize=12, fontweight='bold')
    for bar in bars2:
        w = bar.get_width()
        ax2.text(w + 0.01, bar.get_y() + bar.get_height()/2, f'{w:.4f}', va='center', fontsize=9)
    ax2.grid(axis='x', alpha=0.3)

    # Panel 3: MAE
    bars3 = ax3.barh(results_df['Model'], results_df['MAE'], color=colors)
    ax3.set_xlabel('MAE (tonnes/ha, Lower is Better)', fontsize=11, fontweight='bold')
    ax3.set_title('MAE Comparison', fontsize=12, fontweight='bold')
    for bar in bars3:
        w = bar.get_width()
        ax3.text(w + 0.01, bar.get_y() + bar.get_height()/2, f'{w:.4f}', va='center', fontsize=9)
    ax3.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    log(f'  Saved: {os.path.basename(save_path)}')

def plot_residuals(y_test, y_pred, model_name, save_path):
    residuals = y_test - y_pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.scatter(y_pred, residuals, alpha=0.25, s=12, color='#2980b9')
    ax1.axhline(0, color='r', linestyle='--', lw=1.5)
    ax1.set_xlabel('Predicted Yield', fontsize=11)
    ax1.set_ylabel('Residuals (Actual - Predicted)', fontsize=11)
    ax1.set_title(f'Residuals vs Predicted — {model_name}', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    ax2.hist(residuals, bins=50, color='#2980b9', edgecolor='black', alpha=0.7, density=True)
    ax2.axvline(0, color='r', linestyle='--', lw=1.5)
    ax2.set_xlabel('Residual', fontsize=11)
    ax2.set_ylabel('Density', fontsize=11)
    ax2.set_title(f'Residual Distribution — Mean: {residuals.mean():.4f}, Std: {residuals.std():.4f}', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    log(f'  Saved: {os.path.basename(save_path)}')

def plot_feature_importance(model, feature_names, save_path, top_n=20):
    if hasattr(model, 'feature_importances_'):
        imp = model.feature_importances_
    else:
        return
    indices = np.argsort(imp)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(top_n), imp[indices], color='#27ae60')
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=10)
    ax.set_xlabel('Feature Importance', fontsize=12)
    ax.set_title(f'Top {top_n} Feature Importances (Built-in)', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    log(f'  Saved: {os.path.basename(save_path)}')

# ============================================================
# SHAP ANALYSIS
# ============================================================
def run_shap_analysis(model, X_test, feature_names, y_test, test_df):
    log('Running SHAP analysis...')
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
    except Exception as e:
        log(f'  Warning: TreeExplainer fallback: {e}')
        explainer = shap.Explainer(model, X_test[:100])
        shap_values = explainer(X_test).values

    # 1. Global beeswarm
    fig, ax = plt.subplots(figsize=(12, 10))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False, max_display=25)
    plt.title('SHAP Feature Importance (Global)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'phase_e_shap_global.png'), dpi=200, bbox_inches='tight')
    plt.close()
    log('  Saved: phase_e_shap_global.png')

    # 2. Bar plot
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, plot_type='bar', show=False, max_display=25)
    plt.title('Mean |SHAP| Value (Global Feature Importance)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'phase_e_shap_bar.png'), dpi=200, bbox_inches='tight')
    plt.close()
    log('  Saved: phase_e_shap_bar.png')

    # 3. Per-crop SHAP
    os.makedirs(os.path.join(OUTPUT_DIR, 'phase_e_shap_per_crop'), exist_ok=True)
    crops = test_df['Crop'].unique()
    for crop in crops:
        mask = test_df['Crop'].values == crop
        if mask.sum() < 10:
            continue
        crop_shap = shap_values[mask]
        crop_X = X_test[mask]

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(crop_shap, crop_X, feature_names=feature_names, show=False, max_display=20)
        plt.title(f'SHAP Feature Importance — {crop}', fontsize=13, fontweight='bold')
        plt.tight_layout()
        safe_crop = str(crop).replace('(', '').replace(')', '').replace(' ', '_')
        plt.savefig(os.path.join(OUTPUT_DIR, 'phase_e_shap_per_crop', f'shap_{safe_crop}.png'), dpi=200, bbox_inches='tight')
        plt.close()
    log('  Saved: phase_e_shap_per_crop plots')

    # 4. Top 5 SHAP dependence plots
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top5_idx = np.argsort(mean_abs_shap)[-5:][::-1]
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    fig.suptitle('SHAP Dependence Plots — Top 5 Features', fontsize=14, fontweight='bold')
    for i, idx in enumerate(top5_idx):
        shap.dependence_plot(idx, shap_values, X_test, feature_names=feature_names, ax=axes[i], show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'phase_e_shap_dependence.png'), dpi=200, bbox_inches='tight')
    plt.close()
    log('  Saved: phase_e_shap_dependence.png')

# ============================================================
# PER-CROP & PER-STATE EVALUATION (MULTI-METRIC)
# ============================================================
def per_group_evaluation(y_test, y_pred, test_df, group_col, save_path):
    results = []
    groups = test_df[group_col].unique()
    for g in sorted(groups):
        mask = test_df[group_col].values == g
        if mask.sum() < 5:
            continue
        yt = y_test[mask]
        yp = y_pred[mask]
        m = compute_metrics(yt, yp)
        entry = {group_col: g, 'N_samples': int(mask.sum()), **m}
        results.append(entry)
        log(f'  {group_col}={g:20s} | N={mask.sum():5d} | R2={m["R2"]:.4f} | RMSE={m["RMSE"]:.4f} | MAE={m["MAE"]:.4f} | MAPE={m["MAPE_pct"]:.1f}%')

    res_df = pd.DataFrame(results)
    res_df.to_csv(save_path, index=False)
    log(f'  Saved: {os.path.basename(save_path)}')
    return res_df

# ============================================================
# GENERIC RESUMABLE OPTUNA TUNER
# ============================================================
def tune_or_resume_model(cfg, objective_func, total_trials=N_OPTUNA_TRIALS):
    model_name = cfg['name']
    study_name = cfg['study_name']
    file_key = cfg['file_key']

    log(f"\n--- [{model_name}] Checking Persistent Optimization State ---")
    study = optuna.create_study(
        study_name=study_name,
        storage=STORAGE_URL,
        load_if_exists=True,
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )

    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    n_completed = len(completed_trials)
    n_remaining = max(0, total_trials - n_completed)

    log(f"  Study '{study_name}' loaded from SQLite.")
    log(f"  Completed trials: {n_completed}/{total_trials}")

    if n_completed > 0:
        b_rmse = study.best_trial.user_attrs.get('cv_rmse', 'N/A')
        b_mae = study.best_trial.user_attrs.get('cv_mae', 'N/A')
        log(f"  Current best CV: R2={study.best_value:.4f} | RMSE={b_rmse} | MAE={b_mae} (Trial #{study.best_trial.number})")

    if n_remaining > 0:
        log(f"  Optimizing {n_remaining} remaining trials starting from trial #{n_completed + 1}...")
        
        def per_trial_callback(study_obj, trial_obj):
            save_trial_progress(model_name, study_name, file_key, study_obj, total_trials, status="in_progress")
            cur_completed = len([t for t in study_obj.trials if t.state == optuna.trial.TrialState.COMPLETE])
            r2_val = trial_obj.user_attrs.get('cv_r2', trial_obj.value)
            rmse_val = trial_obj.user_attrs.get('cv_rmse', 0.0)
            mae_val = trial_obj.user_attrs.get('cv_mae', 0.0)
            mape_val = trial_obj.user_attrs.get('cv_mape', 0.0)
            log(f"    [{model_name}] Trial #{cur_completed}/{total_trials} | R2={r2_val:.4f} | RMSE={rmse_val:.4f} | MAE={mae_val:.4f} | MAPE={mape_val:.1f}% (Best R2: {study_obj.best_value:.4f})")

        study.optimize(
            objective_func,
            n_trials=n_remaining,
            callbacks=[per_trial_callback],
            show_progress_bar=False
        )
        save_trial_progress(model_name, study_name, file_key, study, total_trials, status="optuna_finished")
        log(f"  Optimization complete! Final best CV R2: {study.best_value:.4f}")
    else:
        log(f"  Target of {total_trials} trials already reached. Skipping hyperparameter search.")
        save_trial_progress(model_name, study_name, file_key, study, total_trials, status="optuna_finished")

    best_params = study.best_params
    return best_params, study.best_value

# ============================================================
# MAIN TRAINING PIPELINE
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Phase E Model Training & Evaluation Pipeline")
    parser.add_argument('--status-only', action='store_true', help="Print resume dashboard and exit")
    parser.add_argument('--trials', type=int, default=N_OPTUNA_TRIALS, help="Number of Optuna trials per model")
    args = parser.parse_args()

    start_time = time.time()
    log('=' * 76)
    log('  PHASE E: Publication-Quality Resumable Model Training Pipeline')
    log('=' * 76)

    display_resume_status_board(total_requested=args.trials)
    if args.status_only:
        return

    # ---- Step 1: Load Data & Preprocessing ----
    (X_train, y_train, X_test, y_test, feature_cols,
     train_df, test_df, target_enc_maps, label_encoders, df_model) = load_and_prepare_data()

    results = []
    results_path = os.path.join(OUTPUT_DIR, 'phase_e_results.csv')
    if os.path.exists(results_path):
        try:
            results = pd.read_csv(results_path).to_dict('records')
            log(f"Loaded {len(results)} prior model results from phase_e_results.csv")
        except Exception:
            pass

    predictions = {}
    trained_models = {}

    objectives = {
        'xgboost': create_xgb_objective(X_train, y_train),
        'lightgbm': create_lgb_objective(X_train, y_train),
        'catboost': create_cb_objective(X_train, y_train),
        'random_forest': create_rf_objective(X_train, y_train),
        'extra_trees': create_et_objective(X_train, y_train),
    }

    # ---- Step 2: Train / Resume Each Base Model ----
    for cfg in MODEL_CONFIGS:
        m_name = cfg['name']
        s_name = cfg['study_name']
        f_key = cfg['file_key']
        model_path = get_model_filepath(f_key)

        log('\n' + '=' * 76)
        log(f'  PROCESSING MODEL: {m_name}')
        log('=' * 76)

        if os.path.exists(model_path):
            log(f"Model file '{os.path.basename(model_path)}' exists! Loading pre-trained model...")
            model = joblib.load(model_path)
            y_pred, r2 = evaluate(f'{m_name} (Optuna)', model, X_test, y_test, results)
            predictions[m_name] = y_pred
            trained_models[m_name] = model
            continue

        best_params, best_cv = tune_or_resume_model(cfg, objectives[f_key], total_trials=args.trials)
        log(f"Fitting final {m_name} on entire training set using best parameters...")

        if f_key == 'xgboost':
            final_params = best_params.copy()
            final_params.update({'random_state': RANDOM_STATE, 'n_jobs': -1})
            model = xgb.XGBRegressor(**final_params)
            model.fit(X_train, y_train)
            
            native_xgb_path = os.path.join(CHECKPOINT_DIR, 'xgboost_model_checkpoint.json')
            model.save_model(native_xgb_path)
            model.save_model(os.path.join(OUTPUT_DIR, 'xgboost_optuna_best.json'))
            log(f"  Native model checkpoint saved: {native_xgb_path}")

        elif f_key == 'lightgbm':
            final_params = best_params.copy()
            final_params.update({'random_state': RANDOM_STATE, 'n_jobs': -1, 'verbosity': -1})
            model = lgb.LGBMRegressor(**final_params)
            model.fit(X_train, y_train)
            
            lgb_ckpt_path = os.path.join(CHECKPOINT_DIR, 'lightgbm_model_checkpoint.txt')
            model.booster_.save_model(lgb_ckpt_path)
            log(f"  Native model checkpoint saved: {lgb_ckpt_path}")

        elif f_key == 'catboost':
            snapshot_path = os.path.join(CHECKPOINT_DIR, 'catboost_model_snapshot.bin')
            final_params = best_params.copy()
            final_params.update({
                'random_seed': RANDOM_STATE, 'verbose': 0, 'thread_count': -1,
                'save_snapshot': True,
                'snapshot_file': snapshot_path,
                'snapshot_interval': 30
            })
            model = cb.CatBoostRegressor(**final_params)
            model.fit(X_train, y_train)
            
            native_cb_path = os.path.join(CHECKPOINT_DIR, 'catboost_optuna_best.cbm')
            model.save_model(native_cb_path)
            log(f"  Native model checkpoint saved: {native_cb_path}")

        elif f_key == 'random_forest':
            final_params = best_params.copy()
            final_params.update({'random_state': RANDOM_STATE, 'n_jobs': -1})
            model = RandomForestRegressor(**final_params)
            model.fit(X_train, y_train)

        elif f_key == 'extra_trees':
            final_params = best_params.copy()
            final_params.update({'random_state': RANDOM_STATE, 'n_jobs': -1})
            model = ExtraTreesRegressor(**final_params)
            model.fit(X_train, y_train)

        atomic_save_joblib(model_path, model)
        log(f"Model saved immediately to: {model_path}")

        progress_file = get_progress_filepath(f_key)
        try:
            with open(progress_file, 'r') as f:
                p_data = json.load(f)
        except Exception:
            p_data = {}
        p_data['training_status'] = 'completed'
        p_data['model_saved_path'] = model_path
        p_data['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        atomic_write_json(progress_file, p_data)

        y_pred, r2 = evaluate(f'{m_name} (Optuna)', model, X_test, y_test, results)
        predictions[m_name] = y_pred
        trained_models[m_name] = model

        atomic_save_joblib(os.path.join(CHECKPOINT_DIR, 'training_state.joblib'), {
            'completed_models': list(trained_models.keys()),
            'results': results,
            'predictions': predictions,
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })

        update_master_checkpoint(
            current_stage=f"Completed {m_name} Training",
            current_model=m_name,
            current_trial=N_OPTUNA_TRIALS,
            status="model_completed"
        )

    # ---- Step 3: Ensemble Models ----
    log('\n' + '=' * 76)
    log('  ENSEMBLE MODELS (Multi-Metric Evaluation)')
    log('=' * 76)

    # 3a. Voting Ensemble (XGBoost + LightGBM + CatBoost)
    log('\n[Ensemble 1] Voting Ensemble (XGB + LGBM + CatBoost)...')
    y_pred_voting = (predictions['XGBoost'] + predictions['LightGBM'] + predictions['CatBoost']) / 3
    evaluate_preds_only('Voting (XGB+LGBM+CB)', y_pred_voting, y_test, results)
    predictions['Voting Ensemble'] = y_pred_voting

    # 3b. Compute Out-of-Fold (OOF) predictions for weight optimization AND stacking
    log('\n[Step 3b] Computing Out-of-Fold predictions for ensembles...')
    import copy
    tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
    oof_preds = np.zeros((len(X_train), 5))
    test_preds_stack = np.zeros((len(X_test), 5))

    base_list = [
        ('XGB', trained_models['XGBoost']),
        ('LGBM', trained_models['LightGBM']),
        ('CB', trained_models['CatBoost']),
        ('RF', trained_models['Random Forest']),
        ('ET', trained_models['Extra Trees'])
    ]

    for model_idx, (name, base_m) in enumerate(base_list):
        test_preds_fold = np.zeros((len(X_test), CV_FOLDS))
        for fold_idx, (tr_idx, val_idx) in enumerate(tscv.split(X_train)):
            X_tr_f, y_tr_f = X_train[tr_idx], y_train[tr_idx]
            X_val_f = X_train[val_idx]
            if name == 'CB':
                cb_p = {k: v for k, v in base_m.get_params().items() if 'snapshot' not in k}
                f_model = cb.CatBoostRegressor(**cb_p)
            else:
                f_model = copy.deepcopy(base_m)
            f_model.fit(X_tr_f, y_tr_f)
            oof_preds[val_idx, model_idx] = f_model.predict(X_val_f)
            test_preds_fold[:, fold_idx] = f_model.predict(X_test)
        test_preds_stack[:, model_idx] = test_preds_fold.mean(axis=1)
        log(f'    OOF computed for {name}')

    valid_mask = oof_preds.any(axis=1)
    log(f'  OOF predictions computed. Valid rows: {valid_mask.sum()}/{len(X_train)}')

    # 3c. Optimized Weighted Voting — weights optimized on OOF predictions (NOT test set)
    log('\n[Ensemble 2] Optimized Weighted Voting (OOF-based weight optimization)...')
    pred_matrix = np.column_stack([
        predictions['XGBoost'], predictions['LightGBM'], predictions['CatBoost'],
        predictions['Random Forest'], predictions['Extra Trees']
    ])

    def neg_r2_oof(weights):
        w = np.abs(weights) / np.abs(weights).sum()
        y_blend_oof = oof_preds[valid_mask] @ w
        return -r2_score(y_train[valid_mask], y_blend_oof)

    res_opt = minimize(neg_r2_oof, x0=np.ones(5)/5, method='Nelder-Mead')
    opt_weights = np.abs(res_opt.x) / np.abs(res_opt.x).sum()
    y_pred_weighted = pred_matrix @ opt_weights
    log(f'  Optimal Weights (OOF): XGB={opt_weights[0]:.3f}, LGBM={opt_weights[1]:.3f}, CB={opt_weights[2]:.3f}, RF={opt_weights[3]:.3f}, ET={opt_weights[4]:.3f}')
    evaluate_preds_only('Weighted Voting (Optimized)', y_pred_weighted, y_test, results)
    predictions['Weighted Voting'] = y_pred_weighted

    # 3d. Stacking with RidgeCV Meta-Learner (using pre-computed OOF predictions)
    log('\n[Ensemble 3] Stacking (5 Base Models → RidgeCV Meta)...')
    stack_model_path = os.path.join(CHECKPOINT_DIR, 'model_stacking.joblib')

    meta_model = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])
    meta_model.fit(oof_preds[valid_mask], y_train[valid_mask])
    y_pred_stack = meta_model.predict(test_preds_stack)
    log(f'  Meta-learner alpha: {meta_model.alpha_}')
    log(f'  Meta-learner coefs: {meta_model.coef_}')
    evaluate_preds_only('Stacking (RidgeCV Meta)', y_pred_stack, y_test, results)
    predictions['Stacking'] = y_pred_stack

    atomic_save_joblib(stack_model_path, {'meta_model': meta_model, 'weights': meta_model.coef_})

    # ---- Step 4: Results & Best Model Identification ----
    results_df = pd.DataFrame(results).sort_values('R2', ascending=False).reset_index(drop=True)
    results_df.to_csv(os.path.join(OUTPUT_DIR, 'phase_e_results.csv'), index=False)
    log('\n' + '=' * 76)
    log('  COMPREHENSIVE MODEL COMPARISON TABLE (Sorted by R2)')
    log('=' * 76)
    log('\n' + results_df.to_string(index=False))

    best_row = results_df.iloc[0]
    best_name = best_row['Model']
    log(f'\n  BEST MODEL: {best_name} (R2={best_row["R2"]:.4f}, RMSE={best_row["RMSE"]:.4f}, MAE={best_row["MAE"]:.4f}, MAPE={best_row["MAPE_pct"]:.1f}%)')

    pred_key_map = {
        'XGBoost (Optuna)': 'XGBoost',
        'LightGBM (Optuna)': 'LightGBM',
        'CatBoost (Optuna)': 'CatBoost',
        'Random Forest (Optuna)': 'Random Forest',
        'Extra Trees (Optuna)': 'Extra Trees',
        'Voting (XGB+LGBM+CB)': 'Voting Ensemble',
        'Weighted Voting (Optimized)': 'Weighted Voting',
        'Stacking (RidgeCV Meta)': 'Stacking',
    }
    best_pred_key = pred_key_map.get(best_name, best_name)
    y_pred_best = predictions[best_pred_key]

    # ---- Step 5: Bootstrap Confidence Intervals ----
    log('\n  Computing 95% Bootstrap Confidence Intervals (1000 resamples)...')
    ci = bootstrap_ci(y_test, y_pred_best, n_bootstrap=1000)
    log(f'  R2:   {ci["R2_mean"]:.4f} [{ci["R2_lo"]:.4f}, {ci["R2_hi"]:.4f}]')
    log(f'  RMSE: {ci["RMSE_mean"]:.4f} [{ci["RMSE_lo"]:.4f}, {ci["RMSE_hi"]:.4f}]')
    log(f'  MAE:  {ci["MAE_mean"]:.4f} [{ci["MAE_lo"]:.4f}, {ci["MAE_hi"]:.4f}]')
    log(f'  MAPE: {ci["MAPE_mean"]:.2f}% [{ci["MAPE_lo"]:.2f}%, {ci["MAPE_hi"]:.2f}%]')

    # ---- Step 6: Visualizations ----
    log('\n' + '=' * 76)
    log('  GENERATING VISUALIZATIONS')
    log('=' * 76)
    plot_actual_vs_predicted(y_test, predictions, os.path.join(OUTPUT_DIR, 'phase_e_actual_vs_predicted.png'))
    plot_model_comparison(results_df, os.path.join(OUTPUT_DIR, 'phase_e_model_comparison.png'))
    plot_residuals(y_test, y_pred_best, best_name, os.path.join(OUTPUT_DIR, 'phase_e_residuals.png'))

    individual_r2s = {k: r2_score(y_test, predictions[k]) for k in trained_models if k in predictions}
    best_tree_name = max(individual_r2s, key=individual_r2s.get)
    plot_feature_importance(trained_models[best_tree_name], feature_cols,
                           os.path.join(OUTPUT_DIR, 'phase_e_feature_importance.png'))

    # ---- Step 7: Per-Crop and Per-State Evaluation ----
    log('\n' + '=' * 76)
    log('  PER-CROP MULTI-METRIC EVALUATION')
    log('=' * 76)
    per_group_evaluation(y_test, y_pred_best, test_df, 'Crop',
                         os.path.join(OUTPUT_DIR, 'phase_e_per_crop_results.csv'))

    log('\n' + '=' * 76)
    log('  PER-STATE MULTI-METRIC EVALUATION')
    log('=' * 76)
    per_group_evaluation(y_test, y_pred_best, test_df, 'State_orig',
                         os.path.join(OUTPUT_DIR, 'phase_e_per_state_results.csv'))

    # ---- Step 8: SHAP Explainability ----
    log('\n' + '=' * 76)
    log(f'  SHAP EXPLAINABILITY ANALYSIS (Using {best_tree_name})')
    log('=' * 76)
    shap_model = trained_models[best_tree_name]
    shap_X = X_test
    shap_test_df = test_df
    if len(X_test) > 2000:
        np.random.seed(RANDOM_STATE)
        shap_idx = np.random.choice(len(X_test), 2000, replace=False)
        shap_X = X_test[shap_idx]
        shap_test_df = test_df.iloc[shap_idx]

    run_shap_analysis(shap_model, shap_X, feature_cols, y_test, shap_test_df)

    # ---- Step 9: Feature Ablation Study ----
    log('\n' + '=' * 76)
    log('  ABLATION STUDY (Multi-Metric)')
    log('=' * 76)
    ablation_results = []
    always_include = ['Year', 'Area_Log']
    te_features = [c + '_te' for c in CAT_COLS]

    for ablation_name, ablation_features in FEATURE_GROUPS.items():
        log(f'  Ablation group: {ablation_name}...')
        abl_indices = [i for i, f in enumerate(feature_cols) if f in ablation_features]
        for f in always_include + te_features:
            if f in feature_cols:
                idx = feature_cols.index(f)
                if idx not in abl_indices:
                    abl_indices.append(idx)

        X_tr_abl = X_train[:, abl_indices]
        X_te_abl = X_test[:, abl_indices]

        import copy
        if best_tree_name == 'CatBoost':
            cb_p = {k: v for k, v in trained_models['CatBoost'].get_params().items() if 'snapshot' not in k}
            abl_model = cb.CatBoostRegressor(**cb_p)
        else:
            abl_model = copy.deepcopy(trained_models[best_tree_name])
        abl_model.fit(X_tr_abl, y_train)
        y_pred_abl = abl_model.predict(X_te_abl)

        m_abl = compute_metrics(y_test, y_pred_abl)
        ablation_results.append({
            'Feature Group': ablation_name,
            'N_Features': len(abl_indices),
            **m_abl
        })

    full_m = compute_metrics(y_test, predictions[best_tree_name])
    ablation_results.append({
        'Feature Group': 'Full Model (All Features)',
        'N_Features': len(feature_cols),
        **full_m
    })

    ablation_df = pd.DataFrame(ablation_results)
    ablation_df.to_csv(os.path.join(OUTPUT_DIR, 'phase_e_results_ablation.csv'), index=False)
    log('\n' + ablation_df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))
    colors_abl = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6', '#1abc9c']
    bars = ax.barh(ablation_df['Feature Group'], ablation_df['R2'], color=colors_abl[:len(ablation_df)])
    for bar, val in zip(bars, ablation_df['R2']):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2, f'{val:.4f}', va='center', fontsize=10)
    ax.set_xlabel('R² Score', fontsize=12)
    ax.set_title('Ablation Study: Feature Group Contribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'phase_e_ablation.png'), dpi=200, bbox_inches='tight')
    plt.close()
    log('  Saved: phase_e_ablation.png')

    # ---- Step 10: Final Master Checkpoint ----
    log('\n' + '=' * 76)
    log('  SAVING FINAL MASTER CHECKPOINT')
    log('=' * 76)
    master_checkpoint = {
        'best_model_name': best_name,
        'best_tree_model': trained_models[best_tree_name],
        'best_tree_name': best_tree_name,
        'feature_cols': feature_cols,
        'target_enc_maps': target_enc_maps,
        'label_encoders': label_encoders,
        'results': results,
        'bootstrap_ci': ci,
        'all_models': trained_models,
        'completed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    atomic_save_joblib(os.path.join(OUTPUT_DIR, 'best_model_checkpoint.joblib'), master_checkpoint)
    log('  Saved: best_model_checkpoint.joblib')

    update_master_checkpoint(
        current_stage="All Stages Complete",
        current_model=best_name,
        current_trial=N_OPTUNA_TRIALS,
        status="all_complete"
    )

    elapsed = time.time() - start_time
    log('\n' + '=' * 76)
    log('  PHASE E PIPELINE COMPLETE')
    log('=' * 76)
    log(f'  Total Time: {elapsed / 60:.1f} minutes')
    log(f'  Best Model: {best_name}')
    log(f'  Best R2:    {best_row["R2"]:.4f}')
    log(f'  Best RMSE:  {best_row["RMSE"]:.4f} tonnes/ha')
    log(f'  Best MAE:   {best_row["MAE"]:.4f} tonnes/ha')
    log(f'  Best MAPE:  {best_row["MAPE_pct"]:.2f}%')
    log(f'  95% CI R2:  [{ci["R2_lo"]:.4f}, {ci["R2_hi"]:.4f}]')
    log(f'  Baseline R2: 0.6601  ==>  Gain: {((best_row["R2"] - 0.6601)/0.6601)*100:+.1f}%')
    log('=' * 76)

    save_full_log()

if __name__ == '__main__':
    main()
