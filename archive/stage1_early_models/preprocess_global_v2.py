import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def target_encode(train_df, test_df, col, target_col, weight=10):
    # Calculate global mean of the target
    global_mean = train_df[target_col].mean()
    
    # Calculate count and mean of target per category
    agg = train_df.groupby(col)[target_col].agg(['count', 'mean'])
    counts = agg['count']
    means = agg['mean']
    
    # Compute smoothed mean
    smoothed = (counts * means + weight * global_mean) / (counts + weight)
    
    # Map to train and test
    train_encoded = train_df[col].map(smoothed)
    # Fill unseen categories in test with global mean
    test_encoded = test_df[col].map(smoothed).fillna(global_mean)
    
    return train_encoded, test_encoded

def preprocess_data(input_file):
    print(f"Loading data from {input_file}...")
    df = pd.read_excel(input_file)
    
    target_col = 'Yield (per Unit Area)'
    cols_to_remove = ['Production', 'Area Unit', 'Production Unit']
    df = df.drop(columns=[col for col in cols_to_remove if col in df.columns], errors='ignore')
    
    # Clean column names
    new_cols = {}
    for col in df.columns:
        if 'tasmax' in col: new_cols[col] = 'Maximum Temperature (tasmax)'
        elif 'tasmin' in col: new_cols[col] = 'Minimum Temperature (tasmin)'
        elif 'tas' in col and 'Mean' in col: new_cols[col] = 'Mean Temperature (tas)'
    df.rename(columns=new_cols, inplace=True)

    # Ensure Year is numeric and sort for time series
    df['Year'] = pd.to_numeric(df['Year'])
    df.sort_values(by=['State', 'District', 'Season', 'Crop', 'Year'], inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    group_key = ['State', 'District', 'Season', 'Crop']
    
    print("Creating Temporal Features...")
    df['Yield_t-1'] = df.groupby(group_key)[target_col].shift(1)
    df['Rainfall_t-1'] = df.groupby(group_key)['Rainfall (mm)'].shift(1)
    df['NDVI_t-1'] = df.groupby(group_key)['NDVI'].shift(1)
    df['Mean_Temp_t-1'] = df.groupby(group_key)['Mean Temperature (tas)'].shift(1)
    
    df['Rainfall_2yr_avg'] = df.groupby(group_key)['Rainfall (mm)'].rolling(2, min_periods=1).mean().reset_index(level=group_key, drop=True)
    df['Rainfall_3yr_avg'] = df.groupby(group_key)['Rainfall (mm)'].rolling(3, min_periods=1).mean().reset_index(level=group_key, drop=True)
    
    df['NDVI_2yr_avg'] = df.groupby(group_key)['NDVI'].rolling(2, min_periods=1).mean().reset_index(level=group_key, drop=True)
    df['NDVI_3yr_avg'] = df.groupby(group_key)['NDVI'].rolling(3, min_periods=1).mean().reset_index(level=group_key, drop=True)
    
    df['Mean_Temp_2yr_avg'] = df.groupby(group_key)['Mean Temperature (tas)'].rolling(2, min_periods=1).mean().reset_index(level=group_key, drop=True)
    df['Mean_Temp_3yr_avg'] = df.groupby(group_key)['Mean Temperature (tas)'].rolling(3, min_periods=1).mean().reset_index(level=group_key, drop=True)
    
    df['Years_Since_2000'] = df['Year'] - 2000
    
    df['Rainfall_x_NDVI'] = df['Rainfall (mm)'] * df['NDVI']
    df['Temp_x_Rainfall'] = df['Mean Temperature (tas)'] * df['Rainfall (mm)']
    df['Nitrogen_x_OrgCarbon'] = df['Nitrogen (kg/ha)'] * df['Organic Carbon (%)']
    df['Area_x_Rainfall'] = df['Area'] * df['Rainfall (mm)']
    df['Temp_Diff'] = df['Maximum Temperature (tasmax)'] - df['Minimum Temperature (tasmin)']
    
    df.dropna(inplace=True)
    
    # SPLIT BEFORE ENCODING TO PREVENT LEAKAGE
    print("Splitting into Train (<=2015) and Test (>=2016)...")
    train_df = df[df['Year'] <= 2015].copy()
    test_df = df[df['Year'] >= 2016].copy()
    
    cat_cols = ['State', 'District', 'Season', 'Soil Type', 'Crop']
    
    print("Applying Target Encoding to Categorical variables...")
    for col in cat_cols:
        if col in df.columns:
            train_enc, test_enc = target_encode(train_df, test_df, col, target_col)
            # We replace the string columns with their encoded numerical values
            train_df[col] = train_enc
            test_df[col] = test_enc
    
    # Save the datasets
    train_file = 'Global_Train_V2.csv'
    test_file = 'Global_Test_V2.csv'
    print(f"Saving {train_file} and {test_file}...")
    train_df.to_csv(train_file, index=False)
    test_df.to_csv(test_file, index=False)
    print("Done!")

if __name__ == "__main__":
    preprocess_data('Merged_Crop_Climate_Soil_NDVI_Rainfall_Dataset_Converted.xlsx')
