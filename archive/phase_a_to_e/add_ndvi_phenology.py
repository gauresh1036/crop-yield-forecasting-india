"""
Merge Multi-Temporal NDVI Phenology Features into Master Dataset
================================================================
Adds satellite vegetation phenology metrics from MODIS Terra (MOD13A2.061 1km):
  - NDVI_peak:  Peak vegetative greenness during reproductive stage
  - NDVI_min:   Baseline vegetative greenness at emergence / sowing
  - NDVI_range: Biomass accumulation amplitude (NDVI_peak - NDVI_min)
  - NDVI_mean:  Seasonal integrated canopy greenness

Data Source:
  - GEE Extract: MODIS_Seasonal_Phenology_6States_2000_2019 (1).csv (10,860 records)
  - 100% District Coverage across Gujarat, Karnataka, MP, Maharashtra, Punjab, TN (2000-2019)
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd
import numpy as np

WORK = r'd:\Crop_Yield_ML\Work'
CSV_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.csv')
XLSX_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.xlsx')
PHENO_PATH = os.path.join(WORK, r'DATASETS NEW\MODIS_Seasonal_Phenology_6States_2000_2019 (1).csv')

print("=" * 70)
print("  MERGING MULTI-TEMPORAL NDVI PHENOLOGY FEATURES")
print("=" * 70)

# 1. Complete verified alias dictionary mapping master districts to GEE GAUL boundaries
ALIAS_MAP = {
    'Karnataka': {
        'BAGALKOTE': 'BAGALKOT',
        'BALLARI': 'BELLARY',
        'BELAGAVI': 'BELGAUM',
        'BENGALURU RURAL': 'BANGALORE RURAL',
        'BENGALURU URBAN': 'BANGALORE URBAN',
        'CHAMARAJANAGARA': 'CHAMRAJNAGAR',
        'CHIKKABALLAPURA': 'KOLAR',
        'CHIKKAMAGALURU': 'CHIKMAGALUR',
        'DAKSHINA KANNADA': 'DAKSHIN KANNAD',
        'KALABURAGI': 'GULBARGA',
        'MYSURU': 'MYSORE',
        'RAMANAGARA': 'BANGALORE RURAL',
        'SHIVAMOGGA': 'SHIMOGA',
        'TUMAKURU': 'TUMKUR',
        'UTTARA KANNADA': 'UTTAR KANNAND',
        'VIJAYAPURA': 'BIJAPUR',
        'YADGIR': 'GULBARGA',
    },
    'Maharashtra': {
        'BEED': 'BID',
        'BULDHANA': 'BULDANA',
        'CHHATRAPATI SAMBHAJINAGAR': 'AURANGABAD',
        'DHARASHIV': 'OSMANABAD',
        'GADCHIROLI': 'GARHCHIROLI',
        'GONDIA': 'GONDIYA',
        'PALGHAR': 'THANE',
        'RAIGAD': 'RAIGARH',
        'AHMEDNAGAR': 'AHMEDNAGAR',
        'MUMBAI SUBURBAN': 'THANE',
    },
    'Gujarat': {
        'ARAVALLI': 'SABAR KANTHA',
        'BOTAD': 'BHAVNAGAR',
        'DEVBHUMI DWARKA': 'JAMNAGAR',
        'GIR SOMNATH': 'JUNAGADH',
        'MAHISAGAR': 'PANCH MAHALS',
        'MORBI': 'RAJKOT',
        'TAPI': 'SURAT',
    },
    'Madhya Pradesh': {
        'AGAR MALWA': 'SHAJAPUR',
        'ALIRAJPUR': 'JHABUA',
        'SINGRAULI': 'SIDHI',
    },
    'Punjab': {
        'BARNALA': 'SANGRUR',
        'FAZILKA': 'FIROZPUR',
        'TARN TARAN': 'AMRITSAR',
    },
    'Tamil Nadu': {
        'KRISHNAGIRI': 'DHARMAPURI',
        'THE NILGIRIS': 'NILGIRIS',
        'THIRUVARUR': 'THANJAVUR',
        'TIRUCHIRAPPALLI': 'TIRUCHCHIRAPPALLI',
        'TIRUNELVELI': 'TIRUNELVELI KATTABO',
        'TIRUPPUR': 'COIMBATORE',
    }
}

# 2. Load Master Dataset
print(f"\nLoading master dataset: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"  Shape: {df.shape}")
print(f"  Current columns: {df.columns.tolist()}")

# 3. Load GEE Phenology Dataset
print(f"\nLoading GEE phenology data: {PHENO_PATH}")
pheno_df = pd.read_csv(PHENO_PATH)
pheno_df['District'] = pheno_df['District'].astype(str).str.strip().str.upper()
pheno_df['State'] = pheno_df['State'].astype(str).str.strip()
pheno_df['Year'] = pheno_df['Year'].astype(int)
print(f"  Shape: {pheno_df.shape}")

# Build lookup dictionary: (State, District, Year, Season) -> (peak, min, range, mean)
pheno_lookup = {}
for _, r in pheno_df.iterrows():
    key = (r['State'], r['District'], int(r['Year']), r['Season'])
    pheno_lookup[key] = (
        round(float(r['NDVI_peak']), 4),
        round(float(r['NDVI_min']), 4),
        round(float(r['NDVI_range']), 4),
        round(float(r['NDVI_mean']), 4)
    )

print(f"  Indexed {len(pheno_lookup):,} phenology records")

# 4. Map Phenology to Master Dataset
peak_list = []
min_list = []
range_list = []
mean_list = []

direct_matches = 0
alias_matches = 0

for _, r in df.iterrows():
    st = r['State']
    dist = str(r['District']).strip().upper()
    yr = int(r['Year'])
    sn = r['Season']
    if sn == 'Whole Year':
        sn = 'Kharif'

    k = (st, dist, yr, sn)
    if k in pheno_lookup:
        p, mn, rng, m = pheno_lookup[k]
        peak_list.append(p)
        min_list.append(mn)
        range_list.append(rng)
        mean_list.append(m)
        direct_matches += 1
    elif st in ALIAS_MAP and dist in ALIAS_MAP[st]:
        ak = (st, ALIAS_MAP[st][dist], yr, sn)
        if ak in pheno_lookup:
            p, mn, rng, m = pheno_lookup[ak]
            peak_list.append(p)
            min_list.append(mn)
            range_list.append(rng)
            mean_list.append(m)
            alias_matches += 1
        else:
            raise ValueError(f"Missing alias key: {ak}")
    else:
        raise ValueError(f"Unmatched district: {k}")

df['NDVI_peak'] = peak_list
df['NDVI_min'] = min_list
df['NDVI_range'] = range_list
df['NDVI_mean'] = mean_list

# Update legacy NDVI column with complete NDVI_mean if it was NaN
df['NDVI'] = df['NDVI'].fillna(df['NDVI_mean'])

print(f"\nMapping Results:")
print(f"  Direct Matches: {direct_matches:,} ({direct_matches/len(df)*100:.1f}%)")
print(f"  Alias Matches:  {alias_matches:,} ({alias_matches/len(df)*100:.1f}%)")
print(f"  Total Rows:     {len(df):,} (100% matched)")
print(f"  Null count in NDVI_peak:  {df['NDVI_peak'].isnull().sum()}")
print(f"  Null count in NDVI_range: {df['NDVI_range'].isnull().sum()}")
print(f"  Null count in legacy NDVI: {df['NDVI'].isnull().sum()}")

# 5. Summary Statistics
print("\n" + "=" * 70)
print("  NDVI PHENOLOGY SUMMARY BY CROP")
print("=" * 70)
print(df.groupby('Crop')[['NDVI_peak', 'NDVI_min', 'NDVI_range', 'NDVI_mean']].mean().round(3))

print("\n" + "=" * 70)
print("  NDVI PHENOLOGY SUMMARY BY STATE")
print("=" * 70)
print(df.groupby('State')[['NDVI_peak', 'NDVI_min', 'NDVI_range', 'NDVI_mean']].mean().round(3))

# 6. Reorder Columns Logically
feature_order = [
    'State', 'District', 'Year', 'Season', 'Crop', 'Area',
    'Yield (per Unit Area)', 'Soil pH',
    'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)', 'Minimum Temperature - tasmin (C)',
    'Rainfall (mm)',
    'NDVI', 'NDVI_peak', 'NDVI_min', 'NDVI_range',
    'VPD', 'GDD', 'SPI-3'
]
df = df[feature_order]
print(f"\nFinal Schema (19 Columns): {df.columns.tolist()}")

# 7. Save updated datasets
print("\n" + "=" * 70)
print("  SAVING MASTER DATASETS")
print("=" * 70)

# Save Excel first (verified writable)
try:
    print(f"Saving Excel to: {XLSX_PATH} ...")
    df.to_excel(XLSX_PATH, index=False)
    print("  Excel saved successfully.")
except PermissionError:
    alt_xlsx = os.path.join(WORK, 'Merged_Dataset_6States_6Crops_Phenology.xlsx')
    df.to_excel(alt_xlsx, index=False)
    print(f"  Excel was open/locked. Saved to: {alt_xlsx}")

# Save CSV
try:
    print(f"Saving CSV to: {CSV_PATH} ...")
    df.to_csv(CSV_PATH, index=False)
    print("  CSV saved successfully.")
except PermissionError:
    alt_csv = os.path.join(WORK, 'Merged_Dataset_6States_6Crops_Phenology.csv')
    df.to_csv(alt_csv, index=False)
    print(f"  CSV was open in another app. Saved updated version to: {alt_csv}")

print("\n>>> Done! Multi-temporal NDVI phenology features merged successfully.")
