import pandas as pd
import numpy as np

def preprocess_data(input_file, output_file):
    print(f"Loading data from {input_file}...")
    df = pd.read_excel(input_file)
    
    # Identify the target variable
    target_col = 'Yield (per Unit Area)'
    
    # Columns to remove
    cols_to_remove = ['Production', 'Area Unit', 'Production Unit']
    
    # Categorical columns to one-hot encode
    cat_cols = ['State', 'District', 'Season', 'Crop', 'Soil Type']
    
    print("Removing unnecessary columns...")
    df = df.drop(columns=[col for col in cols_to_remove if col in df.columns], errors='ignore')
    
    print("One-hot encoding categorical variables...")
    # Get dummies for categorical columns
    df = pd.get_dummies(df, columns=[col for col in cat_cols if col in df.columns], drop_first=False)
    
    print("Reordering columns to place target variable at the end...")
    # Reorder columns to ensure target is at the end
    cols = [col for col in df.columns if col != target_col]
    if target_col in df.columns:
        cols.append(target_col)
    
    df = df[cols]
    
    print(f"Saving preprocessed data to {output_file}...")
    df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    input_filename = 'Merged_Crop_Climate_Soil_NDVI_Rainfall_Dataset_Converted.xlsx'
    output_filename = 'Preprocessed_Dataset.xlsx'
    preprocess_data(input_filename, output_filename)
