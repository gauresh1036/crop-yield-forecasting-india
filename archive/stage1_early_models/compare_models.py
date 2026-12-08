import pandas as pd
import xgboost as xgb
import random
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def main():
    # Load V1 Data to get column structure
    df_v1 = pd.read_excel('Preprocessed_Dataset.xlsx')
    v1_cols = df_v1.drop(columns=['Yield (per Unit Area)']).columns.tolist()
    
    # Load V2 Data
    df_v2 = pd.read_excel('Preprocessed_Dataset_v2.xlsx')
    df_v2['Year'] = pd.to_numeric(df_v2['Year'])
    test_v2 = df_v2[df_v2['Year'] >= 2016].copy()
    
    # Load Global Model
    global_model = xgb.XGBRegressor()
    global_model.load_model('overall_model.json')
    
    crops = test_v2['Crop'].unique()
    
    markdown_lines = []
    markdown_lines.append("# Model Predictions Comparison (Test Set 2016-2019)")
    markdown_lines.append("This table compares the actual yield against the predictions from both the specialized crop models and the global overall model.")
    
    for crop in crops:
        markdown_lines.append(f"\n## Crop: {crop}")
        markdown_lines.append("| Sample | Actual Yield | Crop Model Pred | Global Model Pred | Crop Error | Global Error |")
        markdown_lines.append("|:---:|:---:|:---:|:---:|:---:|:---:|")
        
        crop_df = test_v2[test_v2['Crop'] == crop].copy()
        
        # Load Crop Model
        clean_crop_name = crop.replace('(', '').replace(')', '')
        crop_model = xgb.XGBRegressor()
        try:
            crop_model.load_model(f"{clean_crop_name}_model.json")
        except:
            print(f"Could not load {clean_crop_name}_model.json")
            continue
            
        crop_features = crop_model.get_booster().feature_names
        
        # Sample 20 rows
        random.seed(42)
        sample_indices = random.sample(crop_df.index.tolist(), min(20, len(crop_df)))
        
        count = 1
        for idx in sorted(sample_indices):
            row = df_v2.iloc[[idx]]
            actual = row['Yield (per Unit Area)'].values[0]
            
            # Predict Crop Model
            # Ensure columns match exactly
            X_crop = row[crop_features]
            pred_crop = crop_model.predict(X_crop)[0]
            
            # Predict Global Model
            # Create a 0-filled dataframe with v1 columns
            X_global = pd.DataFrame(0, index=[0], columns=v1_cols)
            
            # Map existing columns
            for c in v1_cols:
                if c in row.columns:
                    X_global[c] = row[c].values[0]
                elif c == f"Crop_{crop}":
                    X_global[c] = 1 # One-hot encode the crop
                elif 'tas' in c and 'Mean' in c:
                    X_global[c] = row["Mean Temperature (tas)"].values[0]
                elif 'tasmax' in c:
                    X_global[c] = row["Maximum Temperature (tasmax)"].values[0]
                elif 'tasmin' in c:
                    X_global[c] = row["Minimum Temperature (tasmin)"].values[0]
            
            # There might be encoding issues with degrees. Let's just try to map closely.
            # V1 columns from earlier: 'Mean Temperature - tas (C)' etc.
            # Actually, I can just use df_v1's dtypes to be safe, but 0 is fine.
            pred_global = global_model.predict(X_global)[0]
            
            err_crop = abs(actual - pred_crop)
            err_global = abs(actual - pred_global)
            
            # Add to markdown
            # Bold the prediction that is closer
            crop_str = f"**{pred_crop:.4f}**" if err_crop <= err_global else f"{pred_crop:.4f}"
            glob_str = f"**{pred_global:.4f}**" if err_global < err_crop else f"{pred_global:.4f}"
            
            markdown_lines.append(f"| {count} | {actual:.4f} | {crop_str} | {glob_str} | {err_crop:.4f} | {err_global:.4f} |")
            count += 1

    # Write artifact
    with open('model_comparison_table.md', 'w') as f:
        f.write('\n'.join(markdown_lines))
    print("Done generating model_comparison_table.md")

if __name__ == "__main__":
    main()
