import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
# No shap import
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
import warnings
warnings.filterwarnings('ignore')

def evaluate_model(model_name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    print(f"--- {model_name} ---")
    print(f"R²:   {r2:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print("-" * 25)
    return r2, rmse, mae

def main():
    print("Loading data...")
    df = pd.read_excel('Preprocessed_Dataset.xlsx')
    
    # Ensure Year is numeric
    df['Year'] = pd.to_numeric(df['Year'])
    
    # Chronological Split
    train_df = df[(df['Year'] >= 2000) & (df['Year'] <= 2015)]
    test_df = df[(df['Year'] >= 2016) & (df['Year'] <= 2019)]
    
    # Sort training data chronologically for TimeSeriesSplit
    train_df = train_df.sort_values('Year').reset_index(drop=True)
    test_df = test_df.sort_values('Year').reset_index(drop=True)
    
    print(f"Training set size: {len(train_df)} (Years: {train_df['Year'].min()} - {train_df['Year'].max()})")
    print(f"Testing set size: {len(test_df)} (Years: {test_df['Year'].min()} - {test_df['Year'].max()})")
    
    target_col = 'Yield (per Unit Area)'
    
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]
    
    print("\nTraining Baseline XGBoost model...")
    baseline_model = xgb.XGBRegressor(random_state=42)
    baseline_model.fit(X_train, y_train)
    
    y_pred_baseline = baseline_model.predict(X_test)
    evaluate_model("Baseline XGBoost", y_test, y_pred_baseline)
    
    print("\nStarting Hyperparameter Tuning...")
    # TimeSeriesSplit for chronological cross-validation
    tscv = TimeSeriesSplit(n_splits=5)
    
    # Hyperparameter grid
    param_grid = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'min_child_weight': [1, 3, 5, 7],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2, 0.5],
        'reg_alpha': [0, 0.1, 1, 10],
        'reg_lambda': [0, 0.1, 1, 10]
    }
    
    xgb_tune = xgb.XGBRegressor(random_state=42)
    
    # Using RandomizedSearchCV for efficiency
    random_search = RandomizedSearchCV(
        estimator=xgb_tune,
        param_distributions=param_grid,
        n_iter=20,  # adjust number of iterations for speed vs exhaustiveness
        scoring='neg_mean_squared_error',
        cv=tscv,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )
    
    random_search.fit(X_train, y_train)
    
    print("Best parameters found:")
    for k, v in random_search.best_params_.items():
        print(f"  {k}: {v}")
        
    print("\nTraining Final Optimized Model...")
    best_model = random_search.best_estimator_
    
    # Evaluate final model
    y_pred_best = best_model.predict(X_test)
    evaluate_model("Optimized XGBoost", y_test, y_pred_best)
    
    print("\nGenerating Visualizations...")
    
    # 1. Actual vs Predicted Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred_best, alpha=0.5, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel("Actual Yield")
    plt.ylabel("Predicted Yield")
    plt.title("Actual vs Predicted Yield (Optimized XGBoost)")
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png")
    plt.close()
    
    # 2. Residual Plot
    residuals = y_test - y_pred_best
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred_best, residuals, alpha=0.5, color='green')
    plt.axhline(0, color='r', linestyle='--', lw=2)
    plt.xlabel("Predicted Yield")
    plt.ylabel("Residuals")
    plt.title("Residual Plot (Optimized XGBoost)")
    plt.tight_layout()
    plt.savefig("residual_plot.png")
    plt.close()
    
    # 3. Feature Importance Plot (XGBoost built-in)
    plt.figure(figsize=(10, 8))
    # Get top 20 features
    importance = best_model.feature_importances_
    indices = np.argsort(importance)[-20:]
    plt.barh(range(len(indices)), importance[indices], color='b', align='center')
    plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
    plt.xlabel("Relative Importance")
    plt.title("Top 20 Feature Importances (XGBoost)")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()
    
    # 4. SHAP Summary Plot (Manual using XGBoost native SHAP)
    print("Computing SHAP values natively using XGBoost...")
    booster = best_model.get_booster()
    dtest = xgb.DMatrix(X_test)
    shap_values_with_bias = booster.predict(dtest, pred_contribs=True)
    shap_values = shap_values_with_bias[:, :-1]
    
    plt.figure(figsize=(12, 10))
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-20:] # Top 20 features
    
    for i, feature_idx in enumerate(top_indices):
        feature_shap = shap_values[:, feature_idx]
        feature_vals = X_test.iloc[:, feature_idx].values.astype(float)
        
        f_min, f_max = feature_vals.min(), feature_vals.max()
        if f_max > f_min:
            f_norm = (feature_vals - f_min) / (f_max - f_min)
        else:
            f_norm = np.zeros_like(feature_vals)
            
        y_vals = np.full_like(feature_shap, i) + np.random.uniform(-0.15, 0.15, size=len(feature_shap))
        plt.scatter(feature_shap, y_vals, c=f_norm, cmap='coolwarm', alpha=0.6, s=15)
        
    plt.yticks(range(len(top_indices)), [X_test.columns[i] for i in top_indices])
    plt.axvline(0, color='grey', linestyle='--', linewidth=1)
    plt.xlabel('SHAP value (impact on model output)')
    plt.title('SHAP Summary Plot (Top 20 Features)')
    
    sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca())
    cbar.set_label('Feature Value (Low to High)')
    
    plt.tight_layout()
    plt.savefig("shap_summary_plot.png")
    plt.close()
    
    # Save the model
    print("Saving the optimized model to disk...")
    best_model.save_model("optimized_xgboost_model.json")
    
    print("All tasks completed. Visualizations and model saved successfully.")

if __name__ == "__main__":
    main()
