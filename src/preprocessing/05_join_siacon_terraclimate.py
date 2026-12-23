import pandas as pd, numpy as np
import math, os
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import torch
from torch.optim import Adam
import unicodedata

class JoinSiaconTerra:
    def __init__(self):
        self.cultivo=""

    def is_dataframe_empty(self, df: pd.DataFrame) -> bool:
        """Returns True if all values in the DataFrame are NaN or the DataFrame is empty."""
        return df.isna().all().all()

    def fill_na_with_zero(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replaces all NaN or empty string values in the DataFrame with 0."""
        # Replace empty strings with NaN first (optional but useful)
        df = df.replace(r'^\s*$', pd.NA, regex=True)
        
        # Fill NaN values with 0
        return df.fillna(0)

    def process_merge_climate_agri_all_towns(self, State, ClimaTerra):
        """Processes all CSV files in a folder and computes relative humidity for each."""
        
        siacon = f"data/siacondb/saberesStates/municipalities/{State}/" 
        municipalities_joinWeather = f"data/siacondb/saberesStates/municipalities_joinWeather/{State}/" 

       
        for file_name in os.listdir(ClimaTerra):
            if file_name.endswith(".csv"):
                env_path = os.path.join(ClimaTerra, file_name)
                # town = file_path.split('/')
                town = file_name.split('.')[0]
                df_climate = pd.read_csv(env_path, encoding="windows-1252")
                df_climate.drop(columns=['Municipio'], inplace=True)
                df_climate.rename(columns={'Year': 'year'}, inplace=True)
                

                 # Filter agricultural data by cultivo and municipio
                env_path = os.path.join(siacon, f"{file_name}")
                df_agri = pd.read_csv(env_path, encoding="windows-1252")
                # remove duplicates
                # Normalize headers
                df_agri.columns = df_agri.columns.str.strip()

                # Exact columns (as provided)
                group_cols = ["anio", "idmunicipio", "cultivo"]
                sum_cols = ["sembrada", "cosechada", "volumenproduccion", "valorproduccion", "rendimiento", "preciomediorural"]

                # Ensure columns exist and handle minor case differences
                colmap_lower = {c.lower(): c for c in df_agri.columns}
                group_cols = [colmap_lower.get(c.lower(), c) for c in group_cols if c.lower() in colmap_lower]
                sum_cols = [colmap_lower.get(c.lower(), c) for c in sum_cols if c.lower() in colmap_lower]

                # Coerce numeric columns (handle commas or text)
                for c in sum_cols:
                    df_agri[c] = (
                        df_agri[c]
                        .astype(str)
                        .str.replace(",", "", regex=False)
                        .str.replace("\u00a0", "", regex=False)  # non‑breaking space
                    )
                    df_agri[c] = pd.to_numeric(df_agri[c], errors="coerce")

                # Group & aggregate
                final_agri = df_agri.groupby(group_cols, dropna=False, as_index=False)[sum_cols].sum()
                # FIX (2026-12-23, not in the research repo): summing `rendimiento` and
                # `preciomediorural` over sub-records (cycle x water regime x variety) is wrong;
                # recompute them from the summed quantities. The published dataset applies the
                # same fix in dataset/build_zip.py.
                final_agri["rendimiento"] = (final_agri["volumenproduccion"] / final_agri["cosechada"]) \
                    .where(final_agri["cosechada"] > 0, 0.0)
                final_agri["preciomediorural"] = (final_agri["valorproduccion"] / final_agri["volumenproduccion"]) \
                    .where(final_agri["volumenproduccion"] > 0, 0.0)
                # output_file = os.path.join(municipalities_joinWeather, file_name)
                # final_df.to_csv(output_file, index=False)                              

                # Rename a column
                final_agri.rename(columns={'anio': 'year'}, inplace=True)
                df_agri_filtered = final_agri[
                    (final_agri['cultivo'] == self.cultivo)
                ][['year', 'cultivo', 'cosechada', 'volumenproduccion',	'valorproduccion',	'rendimiento',	'preciomediorural']]

                if not self.is_dataframe_empty(df_agri_filtered):
                    df_merged = pd.merge(df_climate, df_agri_filtered,
                        on=['year'], how='left')                    
                    output_file = os.path.join(municipalities_joinWeather, self.cultivo+'_'+file_name)
                    df_merged = self.fill_na_with_zero(df_merged)                    
                    df_merged.to_csv(output_file, index=False)
                    print(f"Processed and saved: {output_file}")


			

Saberes_states = list(["Campeche","Chiapas","Hidalgo","Jalisco","Michoacán","Oaxaca","Puebla","Tabasco","Tlaxcala"])
Commodities = list(["Calabacita","Frijol","Maiz grano","Trigo grano","Cafe cereza"])
merge = JoinSiaconTerra()

irrigation_type = 2 # 1: irrigation 2: Temporal

for State in Saberes_states:
    ClimaTerra = f"data/TerraClimate_Mex/estados/{State}/" 
    for prod in Commodities:
        merge.cultivo = prod
        merge.process_merge_climate_agri_all_towns(State, ClimaTerra)
    

