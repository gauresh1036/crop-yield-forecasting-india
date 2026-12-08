import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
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
    
    print("Applying Log Transformation to Target Variable...")
    y_train_log = np.log1p(y_train)
    
    print("Tuning XGBoost Model on V2 Data...")
    param_grid = {
        'n_estimators': [200, 300, 500, 800],
        'max_depth': [5, 7, 9, 12],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'min_child_weight': [1, 5, 10]
    }
    
    base_model = xgb.XGBRegressor(random_state=42, n_jobs=-1)
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        n_iter=20,
        scoring='neg_mean_squared_error',
        cv=3,
        verbose=1,
        random_state=42,
        n_jobs=-1
    )
    
    random_search.fit(X_train, y_train_log)
    best_model = random_search.best_estimator_
    
    print(f"\nBest Hyperparameters Found:\n{random_search.best_params_}")
    
    print("\nEvaluating Model...")
    y_pred_log = best_model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    
    # Prevent negative yields
    y_pred = np.maximum(0, y_pred)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    print("\n==================================================")
    print("OPTIMIZED XGBOOST (V2 DATA) TEST RESULTS")
    print("==================================================")
    print(f"R-Squared (R²): {r2:.4f}")
    print(f"RMSE:           {rmse:.4f}")
    print(f"MAE:            {mae:.4f}")
    
    print("\nSaving model to global_xgb_v2.json...")
    best_model.save_model("global_xgb_v2.json")
    print("Done!")

if __name__ == "__main__":
    main()
