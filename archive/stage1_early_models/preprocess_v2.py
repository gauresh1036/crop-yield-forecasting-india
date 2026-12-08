import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def preprocess_data(input_file, output_file):
    print(f"Loading data from {input_file}...")
    df = pd.read_excel(input_file)
    
    # Target and drops
    target_col = 'Yield (per Unit Area)'
    cols_to_remove = ['Production', 'Area Unit', 'Production Unit']
    df = df.drop(columns=[col for col in cols_to_remove if col in df.columns], errors='ignore')
    
    # Clean column names (specifically the degree symbols which caused issues before)
    # Mean Temperature - tas (C) -> Mean Temperature (tas)
    new_cols = {}
    for col in df.columns:
        if 'tasmax' in col: new_cols[col] = 'Maximum Temperature (tasmax)'
        elif 'tasmin' in col: new_cols[col] = 'Minimum Temperature (tasmin)'
        elif 'tas' in col and 'Mean' in col: new_cols[col] = 'Mean Temperature (tas)'
    df.rename(columns=new_cols, inplace=True)

    # Ensure Year is numeric and sort
    df['Year'] = pd.to_numeric(df['Year'])
    df.sort_values(by=['State', 'District', 'Season', 'Crop', 'Year'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    # Define grouping key for time-series operations
    group_key = ['State', 'District', 'Season', 'Crop']
    
    print("Creating Lag Features...")
    df['Yield_t-1'] = df.groupby(group_key)[target_col].shift(1)
    df['Rainfall_t-1'] = df.groupby(group_key)['Rainfall (mm)'].shift(1)
    df['NDVI_t-1'] = df.groupby(group_key)['NDVI'].shift(1)
    df['Mean_Temp_t-1'] = df.groupby(group_key)['Mean Temperature (tas)'].shift(1)
    
    print("Creating Rolling Averages...")
    # Using min_periods=1 so we don't lose too much data, but we will still drop NaNs from shift(1)
    df['Rainfall_2yr_avg'] = df.groupby(group_key)['Rainfall (mm)'].rolling(2, min_periods=1).mean().reset_index(level=group_key, drop=True)
    df['Rainfall_3yr_avg'] = df.groupby(group_key)['Rainfall (mm)'].rolling(3, min_periods=1).mean().reset_index(level=group_key, drop=True)
    
    df['NDVI_2yr_avg'] = df.groupby(group_key)['NDVI'].rolling(2, min_periods=1).mean().reset_index(level=group_key, drop=True)
    df['NDVI_3yr_avg'] = df.groupby(group_key)['NDVI'].rolling(3, min_periods=1).mean().reset_index(level=group_key, drop=True)
    
    df['Mean_Temp_2yr_avg'] = df.groupby(group_key)['Mean Temperature (tas)'].rolling(2, min_periods=1).mean().reset_index(level=group_key, drop=True)
    df['Mean_Temp_3yr_avg'] = df.groupby(group_key)['Mean Temperature (tas)'].rolling(3, min_periods=1).mean().reset_index(level=group_key, drop=True)
    
    print("Creating Cyclic/Trend Features...")
    df['Years_Since_2000'] = df['Year'] - 2000
    
    print("Creating Interaction Features...")
    df['Rainfall_x_NDVI'] = df['Rainfall (mm)'] * df['NDVI']
    df['Temp_x_Rainfall'] = df['Mean Temperature (tas)'] * df['Rainfall (mm)']
    df['Nitrogen_x_OrgCarbon'] = df['Nitrogen (kg/ha)'] * df['Organic Carbon (%)']
    df['Area_x_Rainfall'] = df['Area'] * df['Rainfall (mm)']
    df['Temp_Diff'] = df['Maximum Temperature (tasmax)'] - df['Minimum Temperature (tasmin)']
    
    print(f"Dataset shape before dropping NaNs: {df.shape}")
    # Drop rows with NaNs (which will drop the first year of each group due to shift(1))
    df.dropna(inplace=True)
    print(f"Dataset shape after dropping NaNs: {df.shape}")
    
    print("One-hot encoding categorical variables...")
    cat_cols = ['State', 'District', 'Season', 'Soil Type']
    # We do NOT encode 'Crop' because we will filter by 'Crop' column in the next script and train separate models.
    # We leave 'Crop' as a string column.
    df = pd.get_dummies(df, columns=[c for c in cat_cols if c in df.columns], drop_first=False)
    
    # Move Target to the end
    cols = [col for col in df.columns if col != target_col]
    if target_col in df.columns:
        cols.append(target_col)
    df = df[cols]
    
    print(f"Saving to {output_file}...")
    df.to_excel(output_file, index=False)
    print("Done!")

if __name__ == "__main__":
    preprocess_data('Merged_Crop_Climate_Soil_NDVI_Rainfall_Dataset_Converted.xlsx', 'Preprocessed_Dataset_v2.xlsx')
