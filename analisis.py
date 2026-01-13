import pandas as pd
import json
import os
from sklearn.linear_model import LinearRegression
import numpy as np

def load_and_clean_data():
    # Arahkan ke folder 'data' sesuai struktur VS Code kamu
    folder_path = 'data'
    
    # 1. Cari file CSV di dalam folder 'data'
    if not os.path.exists(folder_path):
        raise FileNotFoundError(f"Folder '{folder_path}' tidak ditemukan!")

    csv_files = [f for f in os.listdir(folder_path) if f.endswith('data_pangan_bps.csv')]
    if not csv_files:
        raise FileNotFoundError("File CSV tidak ditemukan di folder data!")
    
    # Gabungkan path folder dengan nama file
    full_path_csv = os.path.join(folder_path, csv_files[0])
    
    # Baca CSV
    df_csv = pd.read_csv(full_path_csv, skiprows=3)
    df_csv = df_csv.dropna(axis=1, how='all').dropna()

    # 2. Baca JSON di dalam folder 'data'
    json_path = os.path.join(folder_path, 'data_sosmed.json')
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            df_sosmed = pd.DataFrame(json.load(f))
    else:
        df_sosmed = pd.DataFrame([{"user": "@rakyat", "mentions": "@BPS", "text": "Harga naik!"}])
    
    return df_csv, df_sosmed

def train_predict_model(df_csv):
    data_angka = df_csv.select_dtypes(include=[np.number])
    if data_angka.empty: return None
    
    y = data_angka.iloc[:, -1].values.reshape(-1, 1) 
    X = np.array(range(len(y))).reshape(-1, 1)
    
    model = LinearRegression()
    model.fit(X, y)
    return model