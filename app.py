import streamlit as st
import pandas as pd
import json
import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from analisis import load_and_clean_data, train_predict_model

# --- BAGIAN 1: LOGIKA ANALISIS ---
def load_and_clean_data():
    # Folder tempat file berada sesuai screenshot kamu
    folder_path = 'data'
    
    # 1. Load Data CSV (BPS)
    csv_name = 'data_pangan_bps.csv'
    full_path_csv = os.path.join(folder_path, csv_name)
    
    if not os.path.exists(full_path_csv):
        st.error(f"File '{csv_name}' tidak ditemukan di folder '{folder_path}'!")
        return None, None

    # Baca CSV (BPS biasanya butuh skiprows=3)
    df_csv = pd.read_csv(full_path_csv, skiprows=3)
    df_csv = df_csv.dropna(axis=1, how='all').dropna()

    # 2. Load Data JSON (Sosmed)
    json_path = os.path.join(folder_path, 'data_sosmed.json')
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            df_sosmed = pd.DataFrame(json.load(f))
    else:
        # Data simulasi jika file JSON tidak terbaca
        df_sosmed = pd.DataFrame([
            {"user": "@ekonomi", "mentions": "@BPS", "text": "Harga pangan naik"},
            {"user": "@rakyat", "mentions": "@ekonomi", "text": "Setuju banget!"}
        ])
    
    return df_csv, df_sosmed

def train_model(df_csv):
    data_angka = df_csv.select_dtypes(include=[np.number])
    if data_angka.empty: return None
    
    y = data_angka.iloc[:, -1].values.reshape(-1, 1)
    X = np.array(range(len(y))).reshape(-1, 1)
    
    model = LinearRegression()
    model.fit(X, y)
    return model, y

# --- BAGIAN 2: TAMPILAN DASHBOARD ---
st.set_page_config(page_title="Big Data Project Pangan", layout="wide")

try:
    df_csv, df_sosmed = load_and_clean_data()
    
    if df_csv is not None:
        st.title("📊 Dashboard Analisis Big Data Pangan")
        st.markdown("---")

        col1, col2 = st.columns([2, 1])

        with col1:
            st.subheader("📈 Prediksi & Tren Harga")
            model, y_real = train_model(df_csv)
            if model:
                prediksi = model.predict([[len(y_real) + 1]])
                st.metric("Estimasi Indeks Bulan Depan", f"{prediksi[0][0]:.2f}")
                st.line_chart(y_real)

        with col2:
            st.subheader("🕸️ Social Network Analysis")
            try:
                # Menentukan kolom untuk SNA
                src = 'user' if 'user' in df_sosmed.columns else df_sosmed.columns[0]
                tgt = 'mentions' if 'mentions' in df_sosmed.columns else df_sosmed.columns[-1]
                
                G = nx.from_pandas_edgelist(df_sosmed, source=src, target=tgt)
                
                # Perbaikan Error Visualisasi: Membersihkan plot secara eksplisit
                plt.close('all') 
                fig, ax = plt.subplots(figsize=(5, 5)) 
                nx.draw(G, with_labels=True, node_color='skyblue', node_size=1200, font_size=8, ax=ax)
                
                st.pyplot(fig)
            except Exception as sna_error:
                st.warning(f"Gagal memuat grafik SNA: {sna_error}")

        st.markdown("---")
        st.subheader("📄 Preview Data Terintegrasi (BPS)")
        st.dataframe(df_csv.head())

except Exception as e:
    st.error(f"Error Sistem: {e}")