import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
import warnings
warnings.filterwarnings('ignore')

def evaluate_model(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    return r2, rmse, mae

def plot_shap(shap_values, X_test, top_indices, crop_name):
    plt.figure(figsize=(12, 10))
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
    plt.title(f'SHAP Summary Plot - {crop_name}')
    
    sm = plt.cm.ScalarMappable(cmap='coolwarm', norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=plt.gca())
    cbar.set_label('Feature Value (Low to High)')
    
    plt.tight_layout()
    plt.savefig(f"{crop_name}_shap_summary.png")
    plt.close()

def main():
    print("Loading preprocessed data...")
    df = pd.read_excel('Preprocessed_Dataset_v2.xlsx')
    
    target_col = 'Yield (per Unit Area)'
    crops = df['Crop'].unique()
    
    results = {}
    
    # Expanded grid
    param_grid = {
        'n_estimators': [200, 300, 500, 800, 1000],
        'learning_rate': [0.01, 0.03, 0.05, 0.1, 0.15, 0.2],
        'max_depth': [4, 6, 8, 10, 12],
        'min_child_weight': [1, 3, 5, 7, 10],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.5, 0.6, 0.8, 1.0],
        'gamma': [0, 0.5, 1, 2, 5],
        'reg_alpha': [0, 0.1, 1, 2, 5],
        'reg_lambda': [0, 0.1, 1, 5, 10]
    }
    
    for crop in crops:
        print(f"\n{'='*50}\nProcessing Crop: {crop}\n{'='*50}")
        crop_df = df[df['Crop'] == crop].copy()
        crop_df.drop(columns=['Crop'], inplace=True)
        
        # Chronological Split
        train_df = crop_df[crop_df['Year'] <= 2015].sort_values('Year').reset_index(drop=True)
        test_df = crop_df[crop_df['Year'] >= 2016].sort_values('Year').reset_index(drop=True)
        
        X_train = train_df.drop(columns=[target_col])
        y_train = train_df[target_col]
        X_test = test_df.drop(columns=[target_col])
        y_test = test_df[target_col]
        
        if len(X_train) == 0 or len(X_test) == 0:
            print(f"Skipping {crop} due to insufficient data split.")
            continue
            
        print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        # --- Pass 1: Feature Selection ---
        print("Pass 1: Identifying useless features...")
        fs_model = xgb.XGBRegressor(random_state=42)
        fs_model.fit(X_train, y_train)
        
        booster = fs_model.get_booster()
        shap_values_bias = booster.predict(xgb.DMatrix(X_train), pred_contribs=True)
        shap_vals = shap_values_bias[:, :-1]
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)
        
        # Keep features with mean SHAP > 0.001
        threshold = 0.001
        keep_indices = np.where(mean_abs_shap > threshold)[0]
        dropped_features = [X_train.columns[i] for i in range(len(X_train.columns)) if i not in keep_indices]
        print(f"Dropping {len(dropped_features)} low-impact features: {dropped_features[:5]}...")
        
        X_train_sel = X_train.iloc[:, keep_indices]
        X_test_sel = X_test.iloc[:, keep_indices]
        
        # --- Pass 2: Hyperparameter Tuning ---
        print("Pass 2: Hyperparameter tuning on selected features...")
        tscv = TimeSeriesSplit(n_splits=5)
        xgb_tune = xgb.XGBRegressor(random_state=42)
        
        random_search = RandomizedSearchCV(
            estimator=xgb_tune,
            param_distributions=param_grid,
            n_iter=20,
            scoring='neg_mean_squared_error',
            cv=tscv,
            verbose=0,
            random_state=42,
            n_jobs=-1
        )
        
        random_search.fit(X_train_sel, y_train)
        best_model = random_search.best_estimator_
        
        print("Best params:", random_search.best_params_)
        
        # Evaluate
        y_pred = best_model.predict(X_test_sel)
        r2, rmse, mae = evaluate_model(y_test, y_pred)
        
        print(f"Test R: {r2:.4f}, RMSE: {rmse:.4f}, MAE: {mae:.4f}")
        results[crop] = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
        
        # Save model
        clean_crop_name = crop.replace('(', '').replace(')', '')
        best_model.save_model(f"{clean_crop_name}_model.json")
        
        # Plots
        plt.figure(figsize=(6, 5))
        plt.scatter(y_test, y_pred, alpha=0.5, color='blue')
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
        plt.title(f"Actual vs Predicted - {crop}")
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.tight_layout()
        plt.savefig(f"{clean_crop_name}_actual_vs_predicted.png")
        plt.close()
        
        # SHAP on test set
        booster_final = best_model.get_booster()
        shap_values_final = booster_final.predict(xgb.DMatrix(X_test_sel), pred_contribs=True)[:, :-1]
        mean_abs_shap_final = np.abs(shap_values_final).mean(axis=0)
        top_n = min(20, len(X_test_sel.columns))
        top_indices = np.argsort(mean_abs_shap_final)[-top_n:]
        
        plot_shap(shap_values_final, X_test_sel, top_indices, clean_crop_name)

    print("\n" + "="*50)
    print("FINAL RESULTS BY CROP")
    print("="*50)
    for c, res in results.items():
        print(f"{c:15s} | R: {res['R2']:.4f} | RMSE: {res['RMSE']:.4f} | MAE: {res['MAE']:.4f}")

if __name__ == "__main__":
    main()
