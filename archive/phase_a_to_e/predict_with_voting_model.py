import os
import joblib
import numpy as np
import pandas as pd

def main():
    candidate_paths = [
        "d:/Crop_Yield_ML/Work/models/voting_ensemble_best.joblib",
        "d:/Crop_Yield_ML/Work/voting_ensemble_best.joblib",
        "models/voting_ensemble_best.joblib",
        "voting_ensemble_best.joblib"
    ]
    model_path = next((p for p in candidate_paths if os.path.exists(p)), candidate_paths[0])
    print(f"Loading Voting Ensemble model from: {model_path}...")
    model = joblib.load(model_path)
    
    print("\n--- Model Details ---")
    print(f"Model Type       : {type(model).__name__}")
    print(f"Base Estimators  : {list(model.named_estimators_.keys())}")
    print(f"Input Features   : {len(model.feature_names_in_)} features")
    print(f"Test Set R²      : {model.metrics_['R2']:.4f}")
    print(f"Test Set RMSE    : {model.metrics_['RMSE']:.4f} tonnes/ha")
    print(f"Test Set MAE     : {model.metrics_['MAE']:.4f} tonnes/ha")
    print(f"Pearson r        : {model.metrics_['Pearson_r']:.4f}")

    # Load 5 sample rows from the held-out test set
    data_path = "d:/Crop_Yield_ML/Work/checkpoints/preprocessed_data.joblib"
    data = joblib.load(data_path)
    X_sample = data['X_test'][:5]
    y_actual = data['y_test'][:5]

    # Predict
    y_pred = model.predict(X_sample)

    print("\n--- Sample Predictions on Held-Out Test Set (2016-2019) ---")
    for i in range(5):
        err = y_pred[i] - y_actual[i]
        pct = (err / y_actual[i]) * 100
        print(f"Sample {i+1}: Actual = {y_actual[i]:.2f} t/ha | Predicted = {y_pred[i]:.2f} t/ha | Error = {err:+.2f} t/ha ({pct:+.1f}%)")

if __name__ == '__main__':
    main()
