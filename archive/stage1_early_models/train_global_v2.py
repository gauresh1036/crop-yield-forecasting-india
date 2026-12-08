import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Loading datasets...")
    train_df = pd.read_csv('Global_Train_V2.csv')
    test_df = pd.read_csv('Global_Test_V2.csv')
    
    target_col = 'Yield (per Unit Area)'
    
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    # 1. Log Transformation
    print("Applying Log Transformation to Target Variable...")
    y_train_log = np.log1p(y_train)
    
    # 2. SHAP Feature Pruning (Pass 1)
    print("Pass 1: Identifying noisy features with XGBoost...")
    fs_model = xgb.XGBRegressor(random_state=42, n_jobs=-1)
    fs_model.fit(X_train, y_train_log)
    
    booster = fs_model.get_booster()
    shap_values_bias = booster.predict(xgb.DMatrix(X_train), pred_contribs=True)
    shap_vals = shap_values_bias[:, :-1]
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    
    # Drop bottom 20% of features
    threshold = np.percentile(mean_abs_shap, 20)
    keep_indices = np.where(mean_abs_shap >= threshold)[0]
    dropped_features = [X_train.columns[i] for i in range(len(X_train.columns)) if i not in keep_indices]
    
    print(f"Dropping {len(dropped_features)} low-impact features: {dropped_features}")
    
    X_train_sel = X_train.iloc[:, keep_indices]
    X_test_sel = X_test.iloc[:, keep_indices]
    
    # 3. Ensemble Stacking Regressor (Pass 2)
    print("Pass 2: Training Ensemble Stacking Regressor...")
    estimators = [
        ('xgb', xgb.XGBRegressor(n_estimators=300, max_depth=7, learning_rate=0.05, 
                                 subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)),
        ('rf', RandomForestRegressor(n_estimators=150, max_depth=15, min_samples_split=5, 
                                     random_state=42, n_jobs=-1)),
        ('gbm', GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, 
                                          random_state=42))
    ]
    
    stacking_model = StackingRegressor(
        estimators=estimators,
        final_estimator=RidgeCV(),
        cv=5,
        n_jobs=-1
    )
    
    stacking_model.fit(X_train_sel, y_train_log)
    
    # 4. Evaluation and Reversing Log Transformation
    print("Evaluating Model...")
    y_pred_log = stacking_model.predict(X_test_sel)
    y_pred = np.expm1(y_pred_log)
    
    # Ensure no negative predictions (impossible for yield)
    y_pred = np.maximum(0, y_pred)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    print("\n==================================================")
    print("GLOBAL MODEL 2.0 TEST RESULTS")
    print("==================================================")
    print(f"R-Squared (R²): {r2:.4f}")
    print(f"RMSE:           {rmse:.4f}")
    print(f"MAE:            {mae:.4f}")
    
    # Save the ensemble model and selected features
    model_data = {
        'model': stacking_model,
        'features': X_train_sel.columns.tolist()
    }
    joblib.dump(model_data, 'global_model_2.pkl')
    print("\nSaved model as global_model_2.pkl")
    
    # Plot Actual vs Predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, color='green')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.title("Actual vs Predicted - Global Model 2.0 (Ensemble)")
    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.tight_layout()
    plt.savefig("global_model_2_actual_vs_predicted.png")
    plt.close()

if __name__ == "__main__":
    main()
