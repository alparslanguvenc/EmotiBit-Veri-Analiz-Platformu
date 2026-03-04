import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import json
import os
import pickle
import threading
import http.server
import socketserver
import math
import xml.etree.ElementTree as ET
import streamlit.components.v1 as components
from scipy import signal
import re
from artifactz_processor import process_eda_artifactz, estimate_sampling_rate
import shutil

st.set_page_config(
    page_title="EmotiBit Analiz Platformu - ArtifactZ",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Kapsamlı EmotiBit Veri Platformu")
st.markdown("""
EmotiBit cihazınızdan kaydettiğiniz **tüm verileri (EDA, İvmeölçer, Jiroskop, Nabız, Isı, Nem vb.) aynı andab** seçip sürükleyerek yükleyin.
Sistem dosyaları türlerine göre otomatik tanıyacak, zaman senkronizasyonunu (Frekans uyumu) sağlayacak ve hepsini birbirine kilitli, eş zamanlı grafiklerde gösterecektir.
""")

st.write("---")

import sys

SAVED_DIR = os.path.join(os.path.dirname(__file__), "saved_analyses")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(SAVED_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

import subprocess
import atexit

# Arka Plan HTTP Sunucusunu Başlat (Video ve Plotly verilerini aktarmak için)
if 'http_server_started' not in st.session_state:
    # Ayrı bir Python sürecinde HTTP sunucusunu başlat (Streamlit thread çakışmalarını önlemek için)
    server_script = os.path.join(os.path.dirname(__file__), "video_server.py")
    
    # Run the server in the background using the same python executable
    process = subprocess.Popen(
        [sys.executable, server_script],
        cwd=os.path.dirname(__file__),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT
    )
    
    # Uygulama kapandığında sunucuyu kapat
    atexit.register(lambda p: p.terminate(), process)
    
    st.session_state.http_server_started = True

# --- YENİ: GPX Okuma ve Haversine Hız Hesaplama ---
def parse_gpx(file_buffer):
    import pandas as pd
    import numpy as np
    tree = ET.parse(file_buffer)
    root = tree.getroot()
    
    def strip_ns(tag):
        return tag.split('}')[-1] if '}' in tag else tag
        
    data = []
    for trk in root.iter():
        if strip_ns(trk.tag) == 'trkpt':
            lat = float(trk.attrib.get('lat', 0))
            lon = float(trk.attrib.get('lon', 0))
            ele_node = None
            time_node = None
            
            for child in trk:
                child_tag = strip_ns(child.tag)
                if child_tag == 'ele': ele_node = child.text
                elif child_tag == 'time': time_node = child.text
                
            if time_node:
                try:
                    t_val = pd.to_datetime(time_node)
                    e_val = float(ele_node) if ele_node else 0.0
                    data.append({'time': t_val, 'lat': lat, 'lon': lon, 'elevation': e_val})
                except Exception:
                    pass
                    
    df = pd.DataFrame(data)
    if df.empty: return df
    
    df = df.sort_values('time').drop_duplicates(subset=['time']).reset_index(drop=True)
    R = 6371.0 
    df['lat_rad'] = np.radians(df['lat'])
    df['lon_rad'] = np.radians(df['lon'])
    df['dlat'] = df['lat_rad'].diff()
    df['dlon'] = df['lon_rad'].diff()
    a = np.sin(df['dlat']/2)**2 + np.cos(df['lat_rad'].shift(1)) * np.cos(df['lat_rad']) * np.sin(df['dlon']/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    df['distance_km'] = R * c
    df['time_diff_hrs'] = df['time'].diff().dt.total_seconds() / 3600.0
    
    df['speed_kmh'] = df['distance_km'] / df['time_diff_hrs']
    df['speed_kmh'] = df['speed_kmh'].fillna(0)
    df.loc[df['speed_kmh'] > 150, 'speed_kmh'] = 0
    df['speed_kmh'] = df['speed_kmh'].rolling(window=3, min_periods=1, center=True).mean()
    
    return df[['time', 'lat', 'lon', 'elevation', 'speed_kmh']]

# Session State Ayarları
if 'clean_series' not in st.session_state:
    st.session_state.clean_series = None
if 'sensor_metadata' not in st.session_state:
    st.session_state.sensor_metadata = {}
if 'gpx_data' not in st.session_state:
    st.session_state.gpx_data = None
if 'analyzed_filename' not in st.session_state:
    st.session_state.analyzed_filename = ""

# --- YAN PANEL (SIDEBAR) GPX EKLEME ---
st.sidebar.header("🗺️ Ekstra Yörünge (GPX)")
st.sidebar.markdown("Komoot veya akıllı saatten alınan GPX kaydını yükleyin.")
gpx_file = st.sidebar.file_uploader("GPX Dosyası (.gpx)", type=['gpx'], key="gpx_sidebar_upload")

if gpx_file:
    with st.spinner("GPX İşleniyor..."):
        try:
            st.session_state.gpx_data = parse_gpx(gpx_file)
            st.sidebar.success("✅ Yüklendi ve Hız/Rakım hesaplandı!")
        except Exception as e:
            st.sidebar.error(f"GPX okuma hatası: {e}")

st.sidebar.markdown("---")

# --- YAN PANEL (SIDEBAR) GEÇMİŞ ANALİZLER ---
st.sidebar.header("🗄️ Geçmiş Analizler")
st.sidebar.markdown("Daha önce kaydettiğiniz laboratuvar analizlerini saniyeler içinde geri çağırın.")

saved_files = [f for f in os.listdir(SAVED_DIR) if f.endswith(".pkl")]

if saved_files:
    selected_save = st.sidebar.selectbox("Kayıtlı Analizler", ["Seçiniz..."] + saved_files)
    
    col_sb1, col_sb2 = st.sidebar.columns(2)
    with col_sb1:
        if st.sidebar.button("Yükle", use_container_width=True) and selected_save != "Seçiniz...":
            try:
                with open(os.path.join(SAVED_DIR, selected_save), "rb") as f:
                    data = pickle.load(f)
                st.session_state.clean_series = data["clean_series"]
                st.session_state.sensor_metadata = data["sensor_metadata"]
                st.session_state.analyzed_filename = data["name"]
                st.sidebar.success("Yüklendi!")
                st.rerun()
            except Exception as e:
                st.sidebar.error(f"Hata: {e}")
    with col_sb2:
        if st.sidebar.button("Sil", use_container_width=True) and selected_save != "Seçiniz...":
            os.remove(os.path.join(SAVED_DIR, selected_save))
            if st.session_state.analyzed_filename == selected_save.replace(".pkl", ""):
                st.session_state.clean_series = None
            st.rerun()
else:
    st.sidebar.info("Henüz kaydedilmiş bir analiz yok.")

st.sidebar.write("---")
if st.sidebar.button("🔄 Yeni Analiz (Ekranı Temizle)"):
    st.session_state.clean_series = None
    st.rerun()

# 1. Toplu Dosya Yükleme Ekranı
uploaded_files = None
if st.session_state.clean_series is None:
    st.header("1. Yeni EmotiBit Dosyalarını Yükleme")
    uploaded_files = st.file_uploader(
    "Lütfen aynı oturuma ait EmotiBit dosyalarınızın tamamını (veya analiz etmek istediklerinizi) tek seferde seçip sürükleyin (.csv)", 
    type=["csv", "json"], 
    accept_multiple_files=True
)

if uploaded_files:
    
    st.success(f"{len(uploaded_files)} adet dosya tespit edildi.")
    st.write("### ⚙️ Dosya ve Sütun Doğrulama")
    st.markdown("Sensör grafiklerinin eksik veya dümdüz (sıfıra yakın) çıkmasının temel sebebi otomatik sistemin yanlış (örneğin cihazın *Paket numarası* gibi) sütununu okumasıdır. Lütfen aşağıdaki her dosya için **Değer (Y Ekseni)** sütununun doğru veriyi (EA, AX, vb.) taşıdığından emin olun. Gerekirse kutuyu açıp değiştirin.")
    
    datasets = {}
    known_tags = [
        'EA', 'EL', 'ER', 'PI', 'PR', 'PG', 'T0', 'T1', 'TH', 
        'AX', 'AY', 'AZ', 'GX', 'GY', 'GZ', 'MX', 'MY', 'MZ', 
        'SA', 'SR', 'SF', 'HR', 'BI', 'H0', 'EI', 'DC', 'DO', 
        'B%', 'BV', 'D%', 'RD', 'PO', 'RS', 'GL', 'GS', 'GB', 
        'GA', 'TL', 'TU', 'TX', 'LM', 'RB', 'RE', 'UN', 'MH', 
        'HE', 'LD', 'LC', 'AK', 'EM', 'timesyncmap', 'timesyncs', 'ML'
    ]
                          
    for i, f in enumerate(uploaded_files):
        f.seek(0)
        if f.name.endswith('.json'):
            continue  # JSON dosyaları csv işleme döngüsünde atlanıyor, aşağıda metadata olarak işleniyor
            
        if f.name.endswith('.csv'):
            try:
                df = pd.read_csv(f, sep=None, engine='python', on_bad_lines='skip')
            except:
                continue
        else:
            continue

                
        # --- ZAMAN SÜTUNU TAHMİNİ ---
        t_col_guess = df.columns[0]
        for c in df.columns:
            if 'time' in str(c).lower() or 'timestamp' in str(c).lower():
                t_col_guess = c
                break
                
        # --- SENSÖR TİPİ (TAG) TAHMİNİ ---
        tag_detected = "Bilinmiyor"
        
        # 1. Önce CSV içindeki sütun isimlerinde direkt tag var mı kontrol edelim
        for tag in known_tags:
            if tag in df.columns or tag.upper() in [str(c).upper() for c in df.columns]:
                tag_detected = tag
                break
                
        # 2. Sütunlarda net bir tag yoksa, dosya adından tag'ı tahmin edelim
        if tag_detected == "Bilinmiyor":
            for tag in known_tags:
                if f"_{tag}." in f.name.upper() or f"{tag}_" in f.name.upper():
                    tag_detected = tag
                    break
                    
        # 3. Klasik isimlendirmelerle fallback arama (eda, gsr, heart)
        if tag_detected == "Bilinmiyor":
            n = f.name.lower()
            if "eda" in n or "gsr" in n: tag_detected = "EA"
            elif "heart" in n or "hr." in n: tag_detected = "HR"
            
        # --- DEĞER SÜTUNU TAHMİNİ ---
        v_col_guess = df.columns[-1] if len(df.columns) > 1 else df.columns[0]
        
        if tag_detected != "Bilinmiyor":
            exact_col = next((c for c in df.columns if str(c).upper() == tag_detected.upper()), None)
            if exact_col:
                v_col_guess = exact_col
            elif tag_detected == 'EA':
                alt_col = next((c for c in df.columns if str(c).upper() in ['EDA', 'EA', 'GSR']), None)
                if alt_col:
                    v_col_guess = alt_col
        
        # Eğer hala bulunamadıysa metadata olmayan ilk sütunu seç
        if v_col_guess == df.columns[-1]:
            for c in df.columns[::-1]:
                n_c = str(c).lower()
                if n_c != str(t_col_guess).lower() and 'packet' not in n_c and 'time' not in n_c and 'type' not in n_c and 'length' not in n_c and 'version' not in n_c:
                    v_col_guess = c
                    break

        # --- ARAYÜZ (Kullanıcı Müdahalesi İçin) ---
        with st.expander(f"📁 {f.name} (Algılanan Tür: {tag_detected})", expanded=(tag_detected=="Bilinmiyor" or tag_detected=="EA")):
            st.write("Dosyanın İlk 2 Satırı (Doğrulamak için inceleyin):")
            st.dataframe(df.head(2))
            
            c1, c2, c3 = st.columns(3)
            with c1:
                options_tag = ["Bilinmiyor"] + known_tags
                idx_tag = options_tag.index(tag_detected) if tag_detected in options_tag else 0
                sel_tag = st.selectbox(f"Algılanan Sensör Türü", options_tag, index=idx_tag, key=f"tag_{i}")
            with c2:
                cols_list = list(df.columns)
                idx_t = cols_list.index(t_col_guess) if t_col_guess in cols_list else 0
                sel_t = st.selectbox(f"Zaman (X Ekseni) Sütunu", cols_list, index=idx_t, key=f"t_{i}")
            with c3:
                idx_v = cols_list.index(v_col_guess) if v_col_guess in cols_list else 0
                sel_v = st.selectbox(f"Değer (Y Ekseni) Sütunu", cols_list, index=idx_v, key=f"v_{i}")
                
        # --- ZAMAN DAMGASI (BAŞLANGIÇ SAATİ) ÇIKARTMA ---
        # 2019-01-30_11-57-13-492.csv gibi EmotiBit dosya isminden asıl kayıt tarihini çıkart
        start_dt = None
        match = re.search(r'(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})(-\d+)?', f.name)
        if match:
            # Örn: 2024-11-14_11-54-36. Sonrasındaki milisaniye (-135729) kısmını atarak net saniyeye yuvarlıyoruz
            dt_str = match.group(1) 
            try:
                start_dt = pd.to_datetime(dt_str, format='%Y-%m-%d_%H-%M-%S')
            except:
                pass

        if sel_tag != "Bilinmiyor":
            datasets[sel_tag] = {
                'filename': f.name,
                'df': df,
                't_col': sel_t,
                'v_col': sel_v,
                'start_dt': start_dt
            }
            
    # Eğer yüklenenler arasında "info.json" tarzında net json dosyası varsa (örneğin _info.json)
    # içindeki verileri sisteme alalım (Örneklem frekansları ve birimler için)
    sensor_metadata = {}
    for f in uploaded_files:
        if f.name.endswith('.json'):
            try:
                f.seek(0)
                json_data = json.load(f)
                
                def extract_metadata(obj):
                    if isinstance(obj, dict):
                        for k, v in obj.items():
                            if isinstance(v, dict) and 'nominal_sampling_rate' in v:
                                sensor_metadata[k] = {
                                    'sample_rate': v.get('nominal_sampling_rate', None),
                                    'units': v.get('units', '')
                                }
                            extract_metadata(v)
                    elif isinstance(obj, list):
                        for item in obj:
                            extract_metadata(item)
                            
                extract_metadata(json_data)
                
                st.info(f"📄 **{f.name}** dosyası okundu. Sensör birimleri ve gerçek örneklem hızları (sampling rates) bu json dosyasındaki kalibrasyon verilerine göre ayarlandı.")
            except Exception as e:
                st.warning(f"{f.name} Okunurken hata oluştu: {str(e)}")
            
    st.write("---")
    
    # --- ANALİZ SEÇENEKLERİ ---
    use_artifactz = st.checkbox("ArtifactZ İle Akıllı Gürültü Temizliği (İsteğe Bağlı)", value=True, help="Hareket (İvme) verisini de hesaba katarak EDA sinyalindeki çukurları ve bozulmaları temizler.")
    st.write("")
    
    # --- ANALİZ AŞAMASI ---
    if st.button("Senkronize Analizi Başlat", type="primary"):
        
        if 'EA' not in datasets:
             st.warning("⚠️ Dosyalarınız arasında EDA (EA) verisi tespit edilemedi. ArtifactZ temizliği için 'EA' verisi zorunludur. Ancak varsa diğer grafikler çizdirilecektir.")
             
        with st.spinner('Tüm veriler zaman damgalarına kilitleniyor, hesaplamalar yapılıyor... Lütfen bekleyin.'):
            
            # Ortak bir Data ve Zaman deposu
            clean_series = {}
            
            # 1. EDA Verisini İşle (ArtifactZ) -> Bu bizim ana zaman eksenimiz (Ref Time) olacak
            eda_time_ref = None
            eda_freq = 15
            
            if 'EA' in datasets:
                eda_df = datasets['EA']['df']
                t_col = datasets['EA']['t_col']
                v_col = datasets['EA']['v_col']
                
                # ZAMAN ÇEVİRİMİ:
                t_num = pd.to_numeric(eda_df[t_col], errors='coerce').values
                v_num = pd.to_numeric(eda_df[v_col], errors='coerce').values
                
                valid = ~np.isnan(t_num) & ~np.isnan(v_num)
                t_clean = t_num[valid]
                v_clean = v_num[valid]
                
                if len(t_clean) > 0:
                     # Gerekliyse Info.json'dan gerçek sample rate'i çek
                     if 'EA' in sensor_metadata and sensor_metadata['EA'].get('sample_rate'):
                         eda_freq = float(sensor_metadata['EA']['sample_rate'])
                     else:
                         eda_freq = estimate_sampling_rate(t_clean)
                         
                     eda_time_ref_num = t_clean # Saf sayısal timestamp interpolasyon için lazım
                     
                     start_dt = datasets['EA'].get('start_dt', None)
                     
                     if start_dt is not None:
                          # Eğer json üzerinden geçerli bir başlangıç saati varsa (TimeShift)
                          if t_clean[0] < 1e8:
                               # Timesync hatalı (Saniye cinsinden sıfırdan başlıyor) -> Başlangıca ekle
                               x_axis_readable = start_dt + pd.to_timedelta(t_clean, unit='s')
                          else:
                               # Epoch ms cinsinden. Sistemin UTC'yi alıp Local time'a kaydırmadığını varsayıp
                               # Epoch'un başlangıcını bulup created_at_dt'ye dayayarak senkronize ediyoruz.
                               raw_dt = pd.to_datetime(t_clean, unit='ms', errors='coerce') if t_clean[0] > 1e11 else pd.to_datetime(t_clean, unit='s', errors='coerce')
                               time_delta = start_dt - raw_dt[0]
                               x_axis_readable = raw_dt + time_delta
                     else:
                          # Info dosyası yoksa varsayılan çevirim (0 tabanlı ise en azından Date Formata çevirelim ki plotly hata vermesin)
                          if t_clean[0] > 1e11:
                               x_axis_readable = pd.to_datetime(t_clean, unit='ms', errors='coerce')
                          elif t_clean[0] > 1e8:
                               x_axis_readable = pd.to_datetime(t_clean, unit='s', errors='coerce')
                          else:
                               x_axis_readable = pd.to_datetime('1970-01-01') + pd.to_timedelta(t_clean, unit='s')
                          
                     eda_time_ref = x_axis_readable
                     
                     # EDA için ivmeölçer var mı? (Gürültü hesabı için AX, AY, AZ)
                     accel_dict = None
                     if 'AX' in datasets and 'AY' in datasets and 'AZ' in datasets:
                          ax_info = datasets['AX']; ay_info = datasets['AY']; az_info = datasets['AZ']
                          
                          def get_clean_array(d_info):
                              dt = pd.to_numeric(d_info['df'][d_info['t_col']], errors='coerce').values
                              dv = pd.to_numeric(d_info['df'][d_info['v_col']], errors='coerce').values
                              val = ~np.isnan(dt) & ~np.isnan(dv)
                              return dt[val], dv[val]
                          
                          t_x, v_x = get_clean_array(ax_info)
                          t_y, v_y = get_clean_array(ay_info)
                          t_z, v_z = get_clean_array(az_info)
                          
                          # enterpolasyon
                          if len(t_x)>0 and len(t_y)>0 and len(t_z)>0:
                               s_idx_x = np.argsort(t_x); s_idx_y = np.argsort(t_y); s_idx_z = np.argsort(t_z)
                               ax_i = np.interp(eda_time_ref_num, t_x[s_idx_x], v_x[s_idx_x])
                               ay_i = np.interp(eda_time_ref_num, t_y[s_idx_y], v_y[s_idx_y])
                               az_i = np.interp(eda_time_ref_num, t_z[s_idx_z], v_z[s_idx_z])
                               accel_dict = {'x': ax_i, 'y': ay_i, 'z': az_i}
                     
                     # ArtifactZ EDA Temizleme (Veya Atlama)
                     if use_artifactz:
                         try:
                             processed_eda = process_eda_artifactz(v_clean, sampling_rate=eda_freq, accel_data=accel_dict)
                             clean_series['EDA'] = {
                                 'time': eda_time_ref,
                                 'Raw': processed_eda['EDA_Raw'],
                                 'Clean': processed_eda['EDA_Clean'],
                                 'Tonic': processed_eda['EDA_Tonic'],
                                 'Phasic': processed_eda['EDA_Phasic'],
                                 'Onsets': processed_eda['SCR_Onsets']
                             }
                         except Exception as e:
                             st.error(f"EDA verisi işlenirken hata: {e}")
                     else:
                         clean_series['EDA'] = {
                             'time': eda_time_ref,
                             'Raw': v_clean
                         }

            # 2. Diğer Tüm Sensörleri Kendi Zamanlarında Oku
            for tag, info in datasets.items():
                if tag == 'EA': continue # EA'yı hallettik
                
                t_num = pd.to_numeric(info['df'][info['t_col']], errors='coerce').values
                t_valid = ~np.isnan(t_num)
                t_clean_all = t_num[t_valid]
                
                is_metadata = tag in ['AK', 'EM', 'RB', 'RD', 'timesyncmap', 'timesyncs', 'TL', 'UN', 'ML', 'LM']
                
                if is_metadata:
                    v_raw = info['df'][info['v_col']].astype(str).values[t_valid]
                    v_clean = v_raw
                    t_clean = t_clean_all
                else:
                    v_num = pd.to_numeric(info['df'][info['v_col']], errors='coerce').values[t_valid]
                    v_valid = ~np.isnan(v_num)
                    t_clean = t_clean_all[v_valid]
                    v_clean = v_num[v_valid]
                
                if len(t_clean) > 0:
                     start_dt = info.get('start_dt', None)
                     
                     if start_dt is not None:
                          if t_clean[0] < 1e8:
                               t_read = start_dt + pd.to_timedelta(t_clean, unit='s')
                          else:
                               raw_dt = pd.to_datetime(t_clean, unit='ms', errors='coerce') if t_clean[0] > 1e11 else pd.to_datetime(t_clean, unit='s', errors='coerce')
                               time_delta = start_dt - raw_dt[0]
                               t_read = raw_dt + time_delta
                     else:
                          if t_clean[0] > 1e11: t_read = pd.to_datetime(t_clean, unit='ms', errors='coerce')
                          elif t_clean[0] > 1e8: t_read = pd.to_datetime(t_clean, unit='s', errors='coerce')
                          else: t_read = pd.to_datetime('1970-01-01') + pd.to_timedelta(t_clean, unit='s')
                     
                     clean_series[tag] = {
                         'time': t_read,
                         'value': v_clean
                     }
            
            st.success("Tüm veriler analiz edildi. Dashboard oluşturuluyor...")
            
            # Sonuçları state'e atıp arayüzü yeniden çizelim
            st.session_state.clean_series = clean_series
            st.session_state.sensor_metadata = sensor_metadata
            st.session_state.analyzed_filename = uploaded_files[0].name.replace(".csv", "") if uploaded_files else "analiz"
            st.rerun()

# Kullanıcı yeni analiz ekranında değilse (Yani analiz halihazırda yapılmışsa veya geçmişten yüklenmişse)
if st.session_state.clean_series is not None:
    clean_series = st.session_state.clean_series
    sensor_metadata = st.session_state.sensor_metadata
    
    st.header(f"📊 Dashboard: {st.session_state.analyzed_filename}")
    
    if st.session_state.get('gpx_data') is not None:
        st.info("🗺️ **GPX Zaman Senkronizasyonu:** Sensör verileri ile GPX rotası arasında zaman farkı varsa, aşağıdaki çubuğu kullanarak GPX verisini ileri/geri kaydırabilirsiniz.")
        gpx_offset = st.slider("GPX Zamanını İleri/Geri Al (Saniye)", min_value=-3600.0, max_value=3600.0, value=0.0, step=1.0)
    else:
        gpx_offset = 0.0

    st.markdown("### 🎛️ Görünüm Ayarları")
    c_layout1, c_layout2 = st.columns(2)
    with c_layout1:
        panel_height = st.slider("Grafik Satır Yüksekliği (px)", min_value=100, max_value=1000, value=250, step=50, help="Her bir sensör grafiğinin ne kadar uzun olacağını belirler.")
    with c_layout2:
        html_height = st.slider("Video ve Grafik Penceresi Tümü (px)", min_value=600, max_value=3000, value=1000, step=50, help="Videonun ve algılayıcı grafiklerinin içinde bulunduğu pencerenin yüksekliği.")

    # --- PROFESYONEL SUBPLOTS DASHBOARD ---

    # Hangi grafiklerin alt alta ekleneceğine karar ver
    plot_panels = []
    
    if 'EDA' in clean_series: 
        if 'Clean' in clean_series['EDA']:
            plot_panels.extend(['EDA Phasic (SCR)', 'EDA Ham Veri (Raw)', 'EDA Temizlenmiş (Clean)', 'EDA Tonic (SCL)'])
        else:
            plot_panels.append('EDA Ham Veri (Raw)')
    
    # EL, ER (Diğer EDA Bileşenleri)
    if 'EL' in clean_series or 'ER' in clean_series: plot_panels.append('Electrodermal Level / Response (EL/ER)')
    
    # Kalp Atışı
    if 'HR' in clean_series or 'BI' in clean_series: plot_panels.append('Kalp Atışı & Aralıkları (HR / BI)')
    
    # PPG
    if 'PI' in clean_series or 'PR' in clean_series or 'PG' in clean_series: plot_panels.append('PPG (İnfrared/Kırmızı/Yeşil Işık)')
    
    # SCR (Skin Conductance Response Amplitude vs)
    if 'SA' in clean_series or 'SR' in clean_series or 'SF' in clean_series: plot_panels.append('SCR Özellikleri (SA/SR/SF)')
    
    # İvme / Motion
    if 'AX' in clean_series or 'AY' in clean_series or 'AZ' in clean_series: plot_panels.append('İvmeölçer (Motion X/Y/Z)')
    if 'GX' in clean_series or 'GY' in clean_series or 'GZ' in clean_series: plot_panels.append('Jiroskop (Gyro X/Y/Z)')
    if 'MX' in clean_series or 'MY' in clean_series or 'MZ' in clean_series: plot_panels.append('Manyetometre (Mag X/Y/Z)')
    
    # Çevre / Vücut Sıcaklığı / Nem
    if 'T0' in clean_series or 'T1' in clean_series or 'TH' in clean_series: plot_panels.append('Sıcaklık (Temperature)')
    if 'H0' in clean_series: plot_panels.append('Nem (Humidity)')
    
    # Batarya & Sistem
    if 'B%' in clean_series or 'BV' in clean_series: plot_panels.append('Batarya (Şarj % / Voltaj)')
    
    # Kalan Datanın Kapsanması (İsteğe bağlı generic çizim için)
    mapped_tags = ['EA', 'EL', 'ER', 'HR', 'BI', 'PI', 'PR', 'PG', 'SA', 'SR', 'SF', 'AX', 'AY', 'AZ', 'GX', 'GY', 'GZ', 'MX', 'MY', 'MZ', 'T0', 'T1', 'TH', 'H0', 'B%', 'BV']
    metadata_tags = ['AK', 'EM', 'RB', 'RD', 'timesyncmap', 'timesyncs', 'TL', 'UN', 'ML', 'LM']
    
    other_tags = [t for t in clean_series.keys() if t not in mapped_tags and t not in metadata_tags and t != 'EDA']
    if len(other_tags) > 0:
        plot_panels.append('Diğer Sensör / Metadata Verileri')
        
    if st.session_state.get('gpx_data') is not None:
        plot_panels.extend(['GPX Rakım (Elevation)', 'GPX Hız (Speed)'])
        
    has_meta = any(t in clean_series for t in metadata_tags)
    if has_meta:
        plot_panels.append('Olay ve Sistem Notları (Event/Meta)')
    
    if len(plot_panels) == 0:
         st.error("Çizilebilir hiçbir grafik bulunamadı.")
    else:
         # Panel başlıklarına JSON'dan gelen gerçek UI Birimlerini ekleme yardımıcısı
         def add_unit(title, tags):
             for tag in tags:
                 if tag in sensor_metadata and sensor_metadata[tag].get('units'):
                     return f"{title} ({sensor_metadata[tag]['units']})"
             return title
             
         # Alt Alta kilitli grafik panelleri oluştur
         specs = [[{"colspan": 2}, None] for _ in plot_panels]
         
         titles = []
         for p in plot_panels:
             if p == 'EDA Ham Veri (Raw)': titles.append(add_unit("EDA Ham Veri (Raw)", ['EA', 'EDA']))
             elif p == 'EDA Temizlenmiş (Clean)': titles.append(add_unit("EDA Temizlenmiş (Clean)", ['EA', 'EDA']))
             elif p == 'EDA Tonic (SCL)': titles.append(add_unit("EDA Tonic (SCL)", ['EA', 'EDA']))
             elif p == 'EDA Phasic (SCR)': titles.append(add_unit("EDA Phasic (SCR)", ['EA', 'EDA']))
             elif p == 'Electrodermal Level / Response (EL/ER)': titles.append(add_unit(p, ['EL', 'ER']))
             elif p == 'Kalp Atışı & Aralıkları (HR / BI)': titles.append(add_unit(p, ['HR', 'BI']))
             elif p == 'PPG (İnfrared/Kırmızı/Yeşil Işık)': titles.append(add_unit(p, ['PI', 'PR', 'PG']))
             elif p == 'SCR Özellikleri (SA/SR/SF)': titles.append(add_unit(p, ['SA', 'SR', 'SF']))
             elif p == 'İvmeölçer (Motion X/Y/Z)': titles.append(add_unit(p, ['AX', 'AY', 'AZ']))
             elif p == 'Jiroskop (Gyro X/Y/Z)': titles.append(add_unit(p, ['GX', 'GY', 'GZ']))
             elif p == 'Manyetometre (Mag X/Y/Z)': titles.append(add_unit(p, ['MX', 'MY', 'MZ']))
             elif p == 'Sıcaklık (Temperature)': titles.append(add_unit(p, ['T0', 'T1', 'TH']))
             elif p == 'Nem (Humidity)': titles.append(add_unit(p, ['H0']))
             elif p == 'Batarya (Şarj % / Voltaj)': titles.append(add_unit(p, ['B%', 'BV']))
             elif p == 'GPX Rakım (Elevation)': titles.append("GPX Rakım (Meters)")
             elif p == 'GPX Hız (Speed)': titles.append("GPX Hız (km/h)")
             elif p == 'Olay ve Sistem Notları (Event/Meta)': titles.append("Olay ve Sistem Notları (AK, UN, EM, RB vb.)")
             else: titles.append(p)
                 
         fig = make_subplots(
             rows=len(plot_panels), cols=2, 
             shared_xaxes='all', # BURASI EN ÖNEMLİ: Tüm kolon ve satırlardaki zaman ekseni SENKRONİZE kilitlenir
             vertical_spacing=0.03,
             specs=specs,
             subplot_titles=titles
         )
         
         row_idx = 1
         
         # 1. EDA Panelleri
         if 'EDA' in clean_series:
             eda = clean_series['EDA']
             
             if 'Clean' in eda:
                 # EDA Phasic (En Üstte İsteniyor - Tam Genişlik)
                 fig.add_trace(go.Scatter(x=eda['time'], y=eda['Phasic'], mode='lines', name='EDA Phasic', line=dict(color='red', width=2)), row=row_idx, col=1)
                 mask = eda['Onsets'] == 1
                 fig.add_trace(go.Scatter(x=eda['time'][mask], y=eda['Phasic'][mask], mode='markers', name='SCR Spike', marker=dict(color='gold', size=6, symbol='star')), row=row_idx, col=1)
                 row_idx += 1
                 
                 # EDA Raw (Tam Genişlik)
                 fig.add_trace(go.Scatter(x=eda['time'], y=eda['Raw'], mode='lines', name='EDA Raw', line=dict(color='lightgray', width=1)), row=row_idx, col=1)
                 row_idx += 1
                 
                 # EDA Clean (Tam Genişlik)
                 fig.add_trace(go.Scatter(x=eda['time'], y=eda['Clean'], mode='lines', name='EDA Clean', line=dict(color='blue', width=2)), row=row_idx, col=1)
                 row_idx += 1
                 
                 # EDA Tonic (Tam Genişlik)
                 fig.add_trace(go.Scatter(x=eda['time'], y=eda['Tonic'], mode='lines', name='EDA Tonic', line=dict(color='green', width=2)), row=row_idx, col=1)
                 row_idx += 1
             else:
                 # Filtre seçilmediyse Sadece Raw
                 fig.add_trace(go.Scatter(x=eda['time'], y=eda['Raw'], mode='lines', name='EDA Raw', line=dict(color='lightgray', width=2)), row=row_idx, col=1)
                 row_idx += 1
             
         # 2. EL / ER
         if 'EL' in clean_series or 'ER' in clean_series:
             if 'EL' in clean_series: fig.add_trace(go.Scatter(x=clean_series['EL']['time'], y=clean_series['EL']['value'], mode='lines', name='EL', line=dict(color='purple', width=1.5)), row=row_idx, col=1)
             if 'ER' in clean_series: fig.add_trace(go.Scatter(x=clean_series['ER']['time'], y=clean_series['ER']['value'], mode='lines', name='ER', line=dict(color='magenta', width=1.5)), row=row_idx, col=1)
             row_idx += 1
             
         # 3. Kalp Atışı (HR, BI)
         if 'HR' in clean_series or 'BI' in clean_series:
             if 'HR' in clean_series: fig.add_trace(go.Scatter(x=clean_series['HR']['time'], y=clean_series['HR']['value'], mode='lines', name='HR (BPM)', line=dict(color='darkred', width=2)), row=row_idx, col=1)
             if 'BI' in clean_series: fig.add_trace(go.Scatter(x=clean_series['BI']['time'], y=clean_series['BI']['value'], mode='lines', name='BI (ms)', line=dict(color='pink', width=1), yaxis='y2'), row=row_idx, col=1)
             row_idx += 1
             
         # 4. PPG
         if any(k in clean_series for k in ['PI', 'PR', 'PG']):
             if 'PI' in clean_series: fig.add_trace(go.Scatter(x=clean_series['PI']['time'], y=clean_series['PI']['value'], mode='lines', name='PPG Infrared', line=dict(color='darkred', width=1)), row=row_idx, col=1)
             if 'PR' in clean_series: fig.add_trace(go.Scatter(x=clean_series['PR']['time'], y=clean_series['PR']['value'], mode='lines', name='PPG Red', line=dict(color='red', width=1.5)), row=row_idx, col=1)
             if 'PG' in clean_series: fig.add_trace(go.Scatter(x=clean_series['PG']['time'], y=clean_series['PG']['value'], mode='lines', name='PPG Green', line=dict(color='green', width=1.5)), row=row_idx, col=1)
             row_idx += 1
             
         # 5. SCR Özellikleri
         if any(k in clean_series for k in ['SA', 'SR', 'SF']):
             if 'SA' in clean_series: fig.add_trace(go.Scatter(x=clean_series['SA']['time'], y=clean_series['SA']['value'], mode='markers', name='SCR Amplitude', marker=dict(color='orange', size=5)), row=row_idx, col=1)
             if 'SR' in clean_series: fig.add_trace(go.Scatter(x=clean_series['SR']['time'], y=clean_series['SR']['value'], mode='markers', name='SCR Rise Time', marker=dict(color='yellow', size=5)), row=row_idx, col=1)
             if 'SF' in clean_series: fig.add_trace(go.Scatter(x=clean_series['SF']['time'], y=clean_series['SF']['value'], mode='markers', name='SCR Frequency', marker=dict(color='red', size=5)), row=row_idx, col=1)
             row_idx += 1
             
         # 6. Accelerometer (Motion)
         if any(k in clean_series for k in ['AX', 'AY', 'AZ']):
             if 'AX' in clean_series: fig.add_trace(go.Scatter(x=clean_series['AX']['time'], y=clean_series['AX']['value'], mode='lines', name='Accel X', line=dict(color='orange', width=1)), row=row_idx, col=1)
             if 'AY' in clean_series: fig.add_trace(go.Scatter(x=clean_series['AY']['time'], y=clean_series['AY']['value'], mode='lines', name='Accel Y', line=dict(color='salmon', width=1)), row=row_idx, col=1)
             if 'AZ' in clean_series: fig.add_trace(go.Scatter(x=clean_series['AZ']['time'], y=clean_series['AZ']['value'], mode='lines', name='Accel Z', line=dict(color='tomato', width=1)), row=row_idx, col=1)
             row_idx += 1
             
         # 7. Gyroscope
         if any(k in clean_series for k in ['GX', 'GY', 'GZ']):
             if 'GX' in clean_series: fig.add_trace(go.Scatter(x=clean_series['GX']['time'], y=clean_series['GX']['value'], mode='lines', name='Gyro X', line=dict(color='cyan', width=1)), row=row_idx, col=1)
             if 'GY' in clean_series: fig.add_trace(go.Scatter(x=clean_series['GY']['time'], y=clean_series['GY']['value'], mode='lines', name='Gyro Y', line=dict(color='deepskyblue', width=1)), row=row_idx, col=1)
             if 'GZ' in clean_series: fig.add_trace(go.Scatter(x=clean_series['GZ']['time'], y=clean_series['GZ']['value'], mode='lines', name='Gyro Z', line=dict(color='dodgerblue', width=1)), row=row_idx, col=1)
             row_idx += 1
             
         # 8. Magnetometer
         if any(k in clean_series for k in ['MX', 'MY', 'MZ']):
             if 'MX' in clean_series: fig.add_trace(go.Scatter(x=clean_series['MX']['time'], y=clean_series['MX']['value'], mode='lines', name='Mag X', line=dict(color='magenta', width=1)), row=row_idx, col=1)
             if 'MY' in clean_series: fig.add_trace(go.Scatter(x=clean_series['MY']['time'], y=clean_series['MY']['value'], mode='lines', name='Mag Y', line=dict(color='orchid', width=1)), row=row_idx, col=1)
             if 'MZ' in clean_series: fig.add_trace(go.Scatter(x=clean_series['MZ']['time'], y=clean_series['MZ']['value'], mode='lines', name='Mag Z', line=dict(color='plum', width=1)), row=row_idx, col=1)
             row_idx += 1
             
         # 9. Temperature
         if any(k in clean_series for k in ['T0', 'T1', 'TH']):
             if 'T0' in clean_series: fig.add_trace(go.Scatter(x=clean_series['T0']['time'], y=clean_series['T0']['value'], mode='lines', name='Temp 0', line=dict(color='gold', width=2)), row=row_idx, col=1)
             if 'T1' in clean_series: fig.add_trace(go.Scatter(x=clean_series['T1']['time'], y=clean_series['T1']['value'], mode='lines', name='Temp 1', line=dict(color='orange', width=2)), row=row_idx, col=1)
             if 'TH' in clean_series: fig.add_trace(go.Scatter(x=clean_series['TH']['time'], y=clean_series['TH']['value'], mode='lines', name='Temp TH', line=dict(color='darkorange', width=2)), row=row_idx, col=1)
             row_idx += 1
             
         # 10. Humidity
         if 'H0' in clean_series:
             fig.add_trace(go.Scatter(x=clean_series['H0']['time'], y=clean_series['H0']['value'], mode='lines', name='Humidity (%)', line=dict(color='aqua', width=2)), row=row_idx, col=1)
             row_idx += 1
             
         # 11. Battery
         if 'B%' in clean_series or 'BV' in clean_series:
             if 'B%' in clean_series: fig.add_trace(go.Scatter(x=clean_series['B%']['time'], y=clean_series['B%']['value'], mode='lines', name='Battery %', line=dict(color='lightgreen', width=2)), row=row_idx, col=1)
             if 'BV' in clean_series: fig.add_trace(go.Scatter(x=clean_series['BV']['time'], y=clean_series['BV']['value'], mode='lines', name='Battery Volts', line=dict(color='limegreen', width=2)), row=row_idx, col=1)
             row_idx += 1
             
         # 12. Generic / Other Tags
         if len(other_tags) > 0:
             for t_idx, t_name in enumerate(other_tags):
                 c = clean_series[t_name]
                 # Make them distinct generic lines or scatter
                 fig.add_trace(go.Scatter(x=c['time'], y=c['value'], mode='lines+markers', name=f'{t_name} Data', opacity=0.7), row=row_idx, col=1)
             row_idx += 1
             
         # 13. GPX (Komoot) Harici Veri Eklentisi
         if st.session_state.get('gpx_data') is not None:
             gpx_df = st.session_state.gpx_data.copy()
             
             # GPX'in ilk zaman damgasını bulun
             gpx_start_time = gpx_df['time'].iloc[0]
             
             # İlk Emotibit sensör dizisinin başlangıcını bulun
             first_series = next(iter(clean_series.values()))
             em_start_time = first_series['time'].iloc[0] if hasattr(first_series['time'], 'iloc') else first_series['time'][0]
             
             # GPX ve Emotibit Zaman Diferansiyeli = GPX Noktalarını Emotibit'in UTC zaman düzlemine kaydır
             if isinstance(em_start_time, pd.Timestamp) and isinstance(gpx_start_time, pd.Timestamp):
                 em_naive = em_start_time.tz_localize(None) if em_start_time.tzinfo else em_start_time
                 gpx_naive = gpx_start_time.tz_localize(None) if gpx_start_time.tzinfo else gpx_start_time
                 time_delta = em_naive - gpx_naive
                 gpx_df['shifted_time'] = gpx_df['time'] + time_delta + pd.to_timedelta(gpx_offset, unit='s')

             else:
                 # Eğer emotibit bir Timestamp değilse (Relative timestamp saniye vs. ise), GPX'i saniyeye çevirip eşitleyelim
                 gpx_rel_sec = (gpx_df['time'] - gpx_start_time).dt.total_seconds()
                 em_start_sec = em_start_time if isinstance(em_start_time, (int, float)) else 0
                 gpx_df['shifted_time'] = em_start_sec + gpx_rel_sec + gpx_offset

             fig.add_trace(go.Scatter(x=gpx_df['shifted_time'], y=gpx_df['elevation'], mode='lines', name='Rakım (m)', line=dict(color='#8B4513', width=2), fill='tozeroy'), row=row_idx, col=1)
             row_idx += 1
             
             fig.add_trace(go.Scatter(x=gpx_df['shifted_time'], y=gpx_df['speed_kmh'], mode='lines', name='Hız (km/h)', line=dict(color='#FF4500', width=2)), row=row_idx, col=1)
             row_idx += 1
             
         # 14. Event ve Metadata (AK, UN, RB, vb.)
         if has_meta:
             for meta_tag in metadata_tags:
                 if meta_tag in clean_series:
                     meta_data = clean_series[meta_tag]
                     y_vals = [meta_tag] * len(meta_data['time'])
                     hover_text = meta_data['value']
                     
                     # Metni 30 karakter ile sınırlayıp uzunsa '...' ile keselim, tooltip'te ise tüm string görünsün
                     short_text = [str(x)[:30] + '...' if len(str(x)) > 30 else str(x) for x in hover_text]
                     
                     fig.add_trace(go.Scatter(
                         x=meta_data['time'], 
                         y=y_vals, 
                         mode='markers+text', 
                         name=meta_tag,
                         text=short_text,
                         textposition="top center",
                         hovertext=hover_text,
                         hoverinfo="x+text+name",
                         marker=dict(symbol='square', size=8, line=dict(width=1, color='DarkSlateGrey'))
                     ), row=row_idx, col=1)
             
             fig.update_yaxes(type='category', row=row_idx, col=1)
             row_idx += 1
             
         # Dashboard Düzenini Ayarla
         fig.update_layout(
             height=panel_height * len(plot_panels), # Her grafik için panel_height uzunluk aç
             hovermode='x unified', # Ortak imleç (Bütün grafikler üst üste biner ayna anda görünür)
             showlegend=True,
             legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
         )
         
         # X Eksenlerini senkronize etme ve görsel düzeltme
         
         # --- ZOOM (Sıkışık Grafiği Önleme) ---
         # Ana eksen referansı olarak EDA'yı baz alıyoruz (veya ilk seriyi). 
         # En küçükten en büyüğe 15 dakika pay ekliyoruz.
         if 'EDA' in clean_series and len(clean_series['EDA']['time']) > 0:
             time_col = clean_series['EDA']['time']
             min_time = time_col.min()
             max_time = time_col.max()
             
             pad = pd.Timedelta(minutes=15)
             xlim_min = min_time - pad
             xlim_max = max_time + pad
             
             fig.update_xaxes(range=[xlim_min, xlim_max])
             
         fig.update_xaxes(showticklabels=True)
         fig.update_xaxes(matches='x') # Tüm x eksenleri ana x eksenine bağlanır
         
         # --- YENİ EKLENTİ: GPX Isı Haritası (Mapbox) Oluşturma ---
         fig_map = None
         if st.session_state.get('gpx_data') is not None and 'EDA' in clean_series and 'Phasic' in clean_series['EDA']:
             gpx_df = st.session_state.gpx_data.copy()
             
             # Yukarıda kaydırdığımız shifted_time ekseni gpx_df içinde halihazırda var.
             # Ancak öncelikle tekrar hesaplayalım ki garanti olsun.
             gpx_start_time = gpx_df['time'].iloc[0]
             em_start_time = clean_series['EDA']['time'].iloc[0] if hasattr(clean_series['EDA']['time'], 'iloc') else clean_series['EDA']['time'][0]
             if isinstance(em_start_time, pd.Timestamp) and isinstance(gpx_start_time, pd.Timestamp):
                 em_naive = em_start_time.tz_localize(None) if em_start_time.tzinfo else em_start_time
                 gpx_naive = gpx_start_time.tz_localize(None) if gpx_start_time.tzinfo else gpx_start_time
                 time_delta = em_naive - gpx_naive
                 gpx_df['shifted_time'] = gpx_df['time'] + time_delta + pd.to_timedelta(gpx_offset, unit='s')
             else:
                 gpx_rel_sec = (gpx_df['time'] - gpx_start_time).dt.total_seconds()
                 em_start_sec = em_start_time if isinstance(em_start_time, (int, float)) else 0
                 gpx_df['shifted_time'] = em_start_sec + gpx_rel_sec + gpx_offset
                 
             # EDA Phasic tablosunu GPX'in shifted_time değerlerine en yakın komşu şeklinde enterpole edelim (As-of merge / Interpolation)
             # Pandas merge_asof için verilerin sıralı olması lazım
             eda_time = clean_series['EDA']['time']
             eda_val = clean_series['EDA']['Phasic']
             
             eda_df = pd.DataFrame({'time': eda_time, 'phasic': eda_val}).sort_values('time')
             gpx_sorted = gpx_df.sort_values('shifted_time')
             
             # Zaman dilimini her iki tarafta da nötrleyelim (TypeError/MergeError önlemi)
             if eda_df['time'].dt.tz is not None:
                 eda_df['time'] = eda_df['time'].dt.tz_localize(None)
             if gpx_sorted['shifted_time'].dt.tz is not None:
                 gpx_sorted['shifted_time'] = gpx_sorted['shifted_time'].dt.tz_localize(None)
             
             # merge_asof ile her GPX noktasına en yakın Emotibit EDA Stres (Phasic) değerini ata
             merged_gpx = pd.merge_asof(gpx_sorted, eda_df, left_on='shifted_time', right_on='time', direction='nearest')
             
             custom_hover = [
                 f"Zaman: {row['shifted_time']}<br>Rakım: {row['elevation']} m<br>Hız: {row['speed_kmh']:.1f} km/h<br>Stres (Phasic SCR): {row['phasic']:.3f} µS"
                 for _, row in merged_gpx.iterrows()
             ]
             
             fig_map = go.Figure(go.Scattermapbox(
                 lat=merged_gpx['lat'],
                 lon=merged_gpx['lon'],
                 mode='markers+lines',
                 line=dict(width=2, color='gray'),
                 marker=dict(
                     size=10,
                     color=merged_gpx['phasic'],
                     colorscale='Inferno',
                     showscale=True,
                     colorbar=dict(title="Stres (Phasic µS)", x=0)
                 ),
                 text=custom_hover,
                 hoverinfo='text',
                 customdata=merged_gpx['shifted_time'] # Click senkronizasyonu için JavaScript'e gönderiyoruz
             ))
             
             fig_map.update_layout(
                 mapbox_style="open-street-map",
                 margin={"r":0,"t":40,"l":0,"b":0},
                 title="GPX Rota Stres Isı Haritası (Kırmızı Renk = Yüksek Terleme/Tepki)",
                 hovermode='closest',
                 mapbox=dict(
                     center=dict(lat=merged_gpx['lat'].mean(), lon=merged_gpx['lon'].mean()),
                     zoom=12
                 )
             )
         
         # --- VİDEO SENKRONİZASYON MODÜLÜ ---
         st.write("---")
         st.subheader("🎬 Deney / Gözlem Kamerası & Tam Senkronizasyon (Video & Harita)")
         st.markdown("Fizyolojik kayıt sırasındaki kamera görüntülerinizi yükleyerek; analiz esnasında grafik üzerindeki zaman çizgisini videoyla eş zamanlı olarak takip edebilirsiniz.")
         
         use_video = st.checkbox("Videolu Eşzamanlı İzleme Modunu Aç", value=False)
         show_default_chart = True
         
         if use_video:
             st.info("💡 **İpucu:** Büyük boyutlu video dosyaları (örneğin 1 GB üzeri) yüklenirken tarayıcı çökebilir veya 'Connection error' hatası alabilirsiniz. Bu durumu önlemek için videoyu bilgisayarınızdan doğrudan dosya yoluyla (Örn: `/Users/isim/Masaüstü/video.mp4`) hedef gösterebilirsiniz.")
             video_input_type = st.radio("Video Yükleme Yöntemi Seçin:", ["Dosya Seç/Sürükle (Küçük Videolar)", "Yerel Dosya Yolu Gir (Büyük Videolar)"])
             
             process_files = []
             video_urls = []
             
             if video_input_type == "Dosya Seç/Sürükle (Küçük Videolar)":
                 video_files = st.file_uploader("Deney / Gözlem Kamerası Videosunu Seçin (.mp4, .mov vb.) [Maksimum 2 Video]", type=["mp4", "MP4", "mov", "MOV", "avi", "mkv", "m4v"], accept_multiple_files=True)
                 if video_files and len(video_files) > 0:
                     process_files = video_files[:2]
                     show_default_chart = False
                     with st.spinner(f"{len(process_files)} Video yükleniyor ve kopyalanıyor..."):
                         for i, v_file in enumerate(process_files):
                             v_name = f"uploaded_video_{i}.mp4"
                             video_path = os.path.join(STATIC_DIR, v_name)
                             with open(video_path, "wb") as f:
                                 f.write(v_file.getbuffer())
                             video_urls.append(f"http://localhost:8555/{v_name}")
                             
             else:
                 video_path_str = st.text_input("Büyük Videonuzun Tam Dosya Yolunu Girin (Örn: /Users/.../video.mp4)")
                 video_path_str_2 = st.text_input("Varsa İkinci Videonun Dosya Yolunu Girin (İsteğe Bağlı)")
                 
                 valid_paths = []
                 if video_path_str and os.path.exists(video_path_str.strip()):
                     valid_paths.append(video_path_str.strip())
                 elif video_path_str:
                     st.error(f"Dosya bulunamadı: {video_path_str}")
                     
                 if video_path_str_2 and os.path.exists(video_path_str_2.strip()):
                     valid_paths.append(video_path_str_2.strip())
                 elif video_path_str_2:
                     st.error(f"Dosya bulunamadı: {video_path_str_2}")
                 
                 if valid_paths:
                     show_default_chart = False
                     with st.spinner(f"{len(valid_paths)} Video taranıyor ve yerel sunucuya kopyalanıyor... (Büyük videolarda birkaç dakika sürebilir)"):
                         for i, v_path in enumerate(valid_paths):
                             v_name = f"local_video_{i}.mp4"
                             dest_path = os.path.join(STATIC_DIR, v_name)
                             try:
                                 shutil.copy2(v_path, dest_path)
                                 video_urls.append(f"http://localhost:8555/{v_name}")
                             except Exception as e:
                                 st.error(f"Video kopyalanırken hata oluştu ({v_path}): {e}")
                                 show_default_chart = True

             if len(video_urls) > 0:
                 with st.spinner("Grafikler eşleştiriliyor..."):
                     # Plotly verilerini static klasöre json olarak kaydet (Hız ve hafıza optimizasyonu)
                     json_path = os.path.join(STATIC_DIR, "plot_data.json")
                     with open(json_path, "w") as f:
                         f.write(fig.to_json())
                         
                     # Harita json verisini dışa aktar
                     if fig_map is not None:
                         map_json_path = os.path.join(STATIC_DIR, "map_data.json")
                         with open(map_json_path, "w") as f:
                             f.write(fig_map.to_json())
                         
                     first_series = next(iter(clean_series.values()))
                     is_datetime = pd.api.types.is_datetime64_any_dtype(first_series['time'])
                     
                     def get_t_val(time_array, idx):
                         try:
                             return time_array.iloc[idx]
                         except AttributeError:
                             return time_array[idx]
                             
                     if is_datetime:
                         t_val = get_t_val(first_series['time'], 0)
                         t_start = t_val.timestamp() * 1000
                         axis_type = "datetime"
                     else:
                         t_start = get_t_val(first_series['time'], 0)
                         axis_type = "numeric"
                         
                     # --- YENİ EKLENEN PEAK & TAP DEDEKTÖRLERİ ---
                     tap_info_html = ""
                     
                     def get_tap_info(axes_tags, title_prefix, icon):
                         if not all(k in clean_series for k in axes_tags):
                             return ""
                             
                         ax_data = clean_series[axes_tags[0]]['value']
                         ay_data = clean_series[axes_tags[1]]['value']
                         az_data = clean_series[axes_tags[2]]['value']
                         
                         ax = ax_data.to_numpy() if hasattr(ax_data, 'to_numpy') else np.array(ax_data)
                         ay = ay_data.to_numpy() if hasattr(ay_data, 'to_numpy') else np.array(ay_data)
                         az = az_data.to_numpy() if hasattr(az_data, 'to_numpy') else np.array(az_data)
                         
                         target_time_series = clean_series[axes_tags[0]]['time']
                         win = signal.windows.hann(5)
                         win = win / sum(win)
                         m_sq = np.power(np.convolve(ax, win, mode='same'), 2) + \
                                np.power(np.convolve(ay, win, mode='same'), 2) + \
                                np.power(np.convolve(az, win, mode='same'), 2)
                         mag = np.diff(np.sqrt(m_sq))
                         
                         # Jiroskop (dönüş) değerleri ivmeden çok daha büyük olabilir, yüzdenpe eşiği dinamikleştiriyoruz
                         threshold = 0.2 if 'A' in axes_tags[0] else np.mean(mag) + np.std(mag) * 3
                         peaks, _ = signal.find_peaks(mag, height=threshold)
                         
                         if len(peaks) > 0:
                             best_idx = peaks[np.argmax(mag[peaks])]
                             
                             t_tap_val = get_t_val(target_time_series, best_idx)
                             if is_datetime:
                                 tap_ms = t_tap_val.timestamp() * 1000
                                 diff_sec = (tap_ms - t_start) / 1000.0
                             else:
                                 diff_sec = t_tap_val - t_start
                             
                             m_tap, s_tap = divmod(diff_sec, 60)
                             h_tap, m_tap = divmod(m_tap, 60)
                             tap_str = f"{int(h_tap):02d}:{int(m_tap):02d}:{int(s_tap):02d}" if h_tap > 0 else f"{int(m_tap):02d}:{int(s_tap):02d}"
                             
                             return f'''
                             <div style="margin-top:10px; padding:10px; background:#e8f4f8; border-radius:8px; border:1px solid #bfe3f0;">
                                 <b style="font-size:14px;">{icon} {title_prefix} Keskin Hareket (Vuruş/Sarsıntı) Tespiti:</b><br>
                                 <span style="font-size:13px;">Kayıt başladıktan <b>{diff_sec:.1f} saniye sonra ({tap_str})</b> tespit edildi.</span>
                                 <div style="margin-top:6px; font-size:13px; display:flex; gap:10px; align-items:center;">
                                     Vurulan/Dönülen anı videoda izleyip bulun ve saniyesini girin: 
                                     <input type="number" id="tap-video-sec-{axes_tags[0]}" value="0" step="0.1" style="width:70px; padding:2px;"> sn
                                     <button onclick="calcOffset{axes_tags[0]}({diff_sec})" style="padding:4px 8px; cursor:pointer; background:#007bff; color:white; border:none; border-radius:4px;">Hesapla & Videoyu Kilitle</button>
                                 </div>
                                 <script>
                                 function calcOffset{axes_tags[0]}(tapSensorSec) {{
                                     let tapVidSec = parseFloat(document.getElementById('tap-video-sec-{axes_tags[0]}').value);
                                     let offset = tapSensorSec - tapVidSec;
                                     let slider = document.getElementById('video-offset');
                                     document.getElementById('offset-val-display').innerText = offset.toFixed(1) + " sn";
                                     slider.value = offset;
                                     slider.dispatchEvent(new Event('input', {{ bubbles: true }}));
                                 }}
                                 </script>
                             </div>
                             '''
                         return ""
                         
                     tap_info_html += get_tap_info(['AX', 'AY', 'AZ'], 'İvmeölçer', '🎯')
                     tap_info_html += get_tap_info(['GX', 'GY', 'GZ'], 'Jiroskop', '🔄')

                     peaks_html = ""
                     if 'EDA' in clean_series:
                         if 'Phasic' in clean_series['EDA']:
                             eda_data = clean_series['EDA']['Phasic']
                             eda_val = eda_data.to_numpy() if hasattr(eda_data, 'to_numpy') else np.array(eda_data)
                         else:
                             eda_data = clean_series['EDA'].get('Raw', clean_series['EDA'].get('value', []))
                             eda_val = eda_data.to_numpy() if hasattr(eda_data, 'to_numpy') else np.array(eda_data)
                             
                         dist = 50 
                         eda_peaks, properties = signal.find_peaks(eda_val, height=np.mean(eda_val) + np.std(eda_val)*1.2, distance=dist)
                         if len(eda_peaks) > 0:
                             peak_heights = properties['peak_heights']
                             if len(peak_heights) > 5:
                                 top_indices = np.argsort(peak_heights)[::-1][:5]
                                 top_peaks = eda_peaks[top_indices]
                                 top_peaks = np.sort(top_peaks)
                             else:
                                 top_peaks = eda_peaks
                             
                             peaks_html += "<div style='margin-top:20px; padding:15px; background:#fff3cd; border: 1px solid #ffeeba; border-radius:8px;'><b>🔥 Kritik Zirveler (En Yüksek Stres / EDA Tepkileri):</b><br><div style='display:flex; gap:10px; flex-wrap:wrap; margin-top:8px;'>"
                             for i, pk_idx in enumerate(top_peaks):
                                 t_pk_val = get_t_val(clean_series['EDA']['time'], pk_idx)
                                 
                                 if is_datetime:
                                     pk_ms = t_pk_val.timestamp() * 1000
                                     pk_sec = (pk_ms - t_start) / 1000.0
                                 else:
                                     pk_sec = t_pk_val - t_start
                                     
                                 m_pk, s_pk = divmod(pk_sec, 60)
                                 h_pk, m_pk = divmod(m_pk, 60)
                                 pk_str = f"{int(h_pk):02d}:{int(m_pk):02d}:{int(s_pk):02d}" if h_pk > 0 else f"{int(m_pk):02d}:{int(s_pk):02d}"
                                 
                                 peaks_html += f"<button onclick='jumpToSegment({pk_sec})' style='padding:8px 12px; background:#dc3545; color:white; border:none; border-radius:4px; font-weight:bold; cursor:pointer; font-size:13px;'>Zirve {i+1} ({pk_str})</button>"
                             
                             peaks_html += "</div><p style='font-size:13px; color:#666; margin-top:10px; margin-bottom:0;'>Butonlara tıklayarak videonun ve grafiğin o anki odak noktasına (± 10 Sn) zıplayabilirsiniz. <button id='zoom-out-btn' onclick='zoomOutSegment()' style='margin-left:10px; padding:4px 8px; font-size:12px; cursor:pointer;'>Büyütmeyi Geri Al (Zoom Out)</button></p></div>"
                     
                     has_map = fig_map is not None
                     video_tags = ""
                     for url in video_urls:
                         video_tags += f'''
                         <video class="sync-video" controls>
                             <source src="{url}" type="video/mp4">
                             Tarayıcınız video oynatmayı desteklemiyor.
                         </video>
                         '''
                     
                     custom_html = f"""
<!DOCTYPE html>
<html>
<head>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        body {{ font-family: -apple-system, sans-serif; margin: 0; padding: 0; background: #ffffff; }}
        #video-container {{ 
            display: flex; justify-content: center; gap: 10px; background: #000; padding: 10px; 
            border-radius: 8px; margin-bottom: 5px; flex-wrap: wrap;
            position: sticky; top: 0; z-index: 9999; box-shadow: 0px 4px 10px rgba(0,0,0,0.5);
        }}
        .sync-video {{ max-height: 400px; max-width: 100%; flex: 1; min-width: 300px; object-fit: contain; }}
        #controls {{ display: flex; align-items: center; justify-content: center; gap: 15px; padding: 15px; background: #f8f9fa; border-radius: 8px; margin-bottom: 5px; border: 1px solid #e0e0e0; flex-wrap: wrap; }}
        #plotly-chart {{ width: 100%; height: {panel_height * len(plot_panels)}px; }}
        #map-chart {{ width: 100%; height: 500px; margin-top: 20px; display: {'block' if has_map else 'none'}; border: 1px solid #ddd; border-radius: 8px; overflow:hidden; }}
        input[type=range] {{ width: 300px; accent-color: #007bff; cursor: pointer; }}
        .slider-container {{ display: flex; flex-direction: column; align-items: center; background: white; padding: 10px 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); width: 100%; max-width: 500px; }}
        .slider-val {{ font-size: 20px; font-weight: bold; color: #dc3545; }}
    </style>
</head>
<body>

<div id="video-container">
    {video_tags}
</div>

<div id="controls">
    <div class="slider-container" style="max-width: 600px;">
        <label style="font-weight:bold; font-size:16px; margin-bottom: 8px;">🎞️ İnce Ayar: Videoyu Geri/İleri Kaydır (Offset)</label>
        <div style="display:flex; width: 100%; justify-content: space-between; align-items: center;">
            <span style="font-size:12px; color:#888;">-7200sn</span>
            <input type="range" id="video-offset" min="-7200" max="7200" value="0" step="0.1" oninput="document.getElementById('offset-val-display').innerText = this.value + ' sn'" style="width: 70%;">
            <span style="font-size:12px; color:#888;">+7200sn</span>
        </div>
        <div style="margin-top: 5px;">Geçerli Gecikme: <span class="slider-val" id="offset-val-display">0.0 sn</span></div>
        
        <div style="margin-top: 15px; padding-top: 15px; border-top: 1px solid #eee; width: 100%; text-align: center;">
            <span style="font-size:14px; font-weight:bold;">Manuel Başlangıç Zamanını Eşleştir:</span><br>
            <span style="font-size:12px; color:#666;">Veri kaydı (0. sn) başladığında videonun tam olarak nerede olduğunu biliyorsanız yazın (Örn: 164 veya 02:44)</span><br>
            <div style="margin-top: 8px; display:flex; justify-content:center; gap:10px;">
                <input type="text" id="manual-sync-time" placeholder="Zaman (sn, dk:sn veya sa:dk:sn)" style="padding: 5px; width: 220px; font-size: 14px; text-align: center; border: 1px solid #ccc; border-radius: 4px;">
                <button onclick="applyManualSync()" style="padding: 6px 12px; background: #28a745; color: white; border: none; border-radius: 4px; cursor: pointer; font-size: 14px; font-weight: bold;">Videoyu Ayarla</button>
            </div>
            <script>
            function applyManualSync() {{
                let inputStr = document.getElementById('manual-sync-time').value.trim();
                if (!inputStr) return;
                
                let vidSec = 0;
                let parts = inputStr.split(':');
                if (parts.length === 3) {{
                    vidSec = parseInt(parts[0]) * 3600 + parseInt(parts[1]) * 60 + parseFloat(parts[2]);
                }} else if (parts.length === 2) {{
                    vidSec = parseInt(parts[0]) * 60 + parseFloat(parts[1]);
                }} else {{
                    vidSec = parseFloat(inputStr);
                }}
                
                if (isNaN(vidSec)) {{
                    alert("Geçersiz zaman formatı. Lütfen saniye olarak (örn. 164) veya dakika:saniye olarak (örn. 2:44) girin.");
                    return;
                }}
                
                // offset = sensorSec - vidSec => 0 - vidSec
                let newOffset = -vidSec;
                let offsetInput = document.getElementById('video-offset');
                offsetInput.value = newOffset;
                document.getElementById('offset-val-display').innerText = newOffset + ' sn';
                offsetInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
            }}
            </script>
        </div>
    </div>
    
    <div style="font-size:13px; color:#555; max-width:400px; line-height:1.4; padding:10px;">
        <i>Yukarıdaki çubuğu kaydırarak grafikteki videoyla uyuşmayı ince ayarlayabilirsiniz. Ayrıca, haritaya veya grafik hatlarına tıklayarak videonun ilgili anına hemen atlayabilirsiniz.</i>
    </div>
</div>

{{tap_info_html}}
{{peaks_html}}

<div id="plotly-chart">
    <h3 style='text-align:center; margin-top: 50px; color:#888;'>Grafik Verileri Oluşturuluyor... Lütfen bekleyin.</h3>
</div>

<script>
    const videos = document.querySelectorAll('.sync-video');
    const masterVideo = videos[0]; // İlk videoyu referans (timeline) alıyoruz
    const offsetInput = document.getElementById('video-offset');
    const plotDiv = document.getElementById('plotly-chart');
    const mapDiv = document.getElementById('map-chart');
    const axisType = "{axis_type}";
    const t_start = {t_start};
    const hasMap = {str(has_map).lower()};
    
    // Tüm videoları aynı saniyeye set edip oynatacak yardımcı fonksiyon
    function updateAllVideos(vidSec, play = false) {{
        videos.forEach(v => {{
            v.currentTime = vidSec;
            if(play) v.play();
        }});
    }}
    
    // YENİ EK: Atlamak ve segment kırmak için scriptler
    window.jumpToSegment = function(sensorSec) {{
        let offset = parseFloat(offsetInput.value) || 0;
        let vidSec = sensorSec - offset;
        if(vidSec < 0) vidSec = 0;
        updateAllVideos(vidSec, true);
        
        let x_min, x_max;
        if (axisType === "datetime") {{
            x_min = new Date(t_start + (sensorSec - 10) * 1000).toISOString().replace('T', ' ').replace('Z', '');
            x_max = new Date(t_start + (sensorSec + 10) * 1000).toISOString().replace('T', ' ').replace('Z', '');
        }} else {{
            x_min = t_start + sensorSec - 10;
            x_max = t_start + sensorSec + 10;
        }}
        Plotly.relayout(plotDiv, {{ 'xaxis.range': [x_min, x_max] }});
    }};
    
    window.zoomOutSegment = function() {{
        Plotly.relayout(plotDiv, {{ 'xaxis.autorange': true }});
    }};
    
    // Ortak Tıklama Yöneticisi: Grafikte ya da Haritada bir yere tıklanınca Video oraya atlasın
    function handlePlotClick(data) {{
        if (!data.points || data.points.length === 0) return;
        let point = data.points[0];
        let clickedTimeMs;
        
        let rawTime = point.x; 
        if (point.customdata) {{ rawTime = point.customdata; }}
        
        if (axisType === "datetime") {{
            clickedTimeMs = new Date(rawTime).getTime();
        }} else {{
            clickedTimeMs = rawTime * 1000;
        }}
        
        let sensorSec = (clickedTimeMs - t_start) / 1000.0;
        let offset = parseFloat(offsetInput.value) || 0;
        let vidSec = sensorSec - offset;
        if(vidSec < 0) vidSec = 0;
        
        updateAllVideos(vidSec, false);
    }}
    
    // JSON'ı fetch ederek Plotly grafiğini oluştur
    fetch('http://localhost:8555/plot_data.json')
    .then(r => r.json())
    .then(figData => {{
        plotDiv.innerHTML = "";
        Plotly.newPlot(plotDiv, figData.data, figData.layout).then(() => {{
             
             plotDiv.on('plotly_click', handlePlotClick);
             
             // Haritayı getir (eğer GPX varsa)
             if (hasMap) {{
                 fetch('http://localhost:8555/map_data.json')
                 .then(r => r.json())
                 .then(mapData => {{
                     mapDiv.innerHTML = "";
                     Plotly.newPlot(mapDiv, mapData.data, mapData.layout).then(() => {{
                         mapDiv.on('plotly_click', handlePlotClick);
                     }});
                 }});
             }}
             
             // Video saniyesi değiştikçe grafikte imleci oynat
             const updateCursor = () => {{
                 let offset = parseFloat(offsetInput.value) || 0;
                 let x_val;
                 let current_ms;
                 if (axisType === "datetime") {{
                     current_ms = t_start + (offset * 1000) + (masterVideo.currentTime * 1000);
                     x_val = new Date(current_ms).toISOString().replace('T', ' ').replace('Z', '');
                 }} else {{
                     x_val = t_start + offset + masterVideo.currentTime;
                     current_ms = x_val * 1000;
                 }}
                 
                 // Dikey çizgiyi Plotly Shapes ile manipüle et (Grafik Üzerinde)
                 Plotly.relayout(plotDiv, {{
                     'shapes': [{{
                         type: 'line', x0: x_val, y0: 0, x1: x_val, y1: 1, xref: 'x', yref: 'paper', line: {{color: 'red', width: 2, dash: 'dot'}}
                     }}]
                 }});
             }};
             
             setTimeout(updateCursor, 500);
             if(masterVideo) {{
                 masterVideo.addEventListener('timeupdate', updateCursor);
                 masterVideo.addEventListener('seeking', updateCursor);
                 masterVideo.addEventListener('seeked', updateCursor);
             }}
             // Eger slider'den offset degisirse, videoyu da oynatalim gorsel dussun
             offsetInput.addEventListener('input', () => {{
                 updateCursor();
             }});
        }});
    }})
    .catch(e => {{
        plotDiv.innerHTML = "<h3 style='color:red; text-align:center;'>Hata: Grafik JSON datası okunamadı! Streamlit Static Config dosyasının yürürlükte olduğundan emin olun. App'i tamamen kapatıp tekrar başlatmanız gerekebilir.</h3>";
        console.error(e);
    }});
</script>
</body>
</html>
                             """
                     components.html(custom_html, height=html_height, scrolling=True)
                     st.success("Video ve Laboratuvar verileri başarıyla eşleştirildi!")
         
         if show_default_chart:
             st.plotly_chart(fig, use_container_width=True)
             st.success("Tüm sensör verileri senkronize olarak görselleştirildi. Yukarıdaki herhangi bir grafikte fareyi oynattığınızda (veya yakınlaştırma yaptığınızda) diğer grafikler de aynı milisaniyedeki durumu gösterecektir.")
         
         # --- KAYDETME ALANI (GEÇMİŞE EKLEME) ---
         st.write("---")
         st.subheader("💾 Bu Analizi Kaydet")
         st.markdown("Analiz işlemlerinin baştan uzun sürmemesi veya daha sonra kıyaslama yapmak için bu grafikleri/verileri geçmişe kaydedebilirsiniz.")
         
         c_name, c_btn = st.columns([3, 1])
         with c_name:
             save_name = st.text_input("Kayıt Dosyası Adı:", value=st.session_state.analyzed_filename)
         with c_btn:
             st.write("")
             st.write("")
             if st.button("Kalıcı Olarak Geçmişe Kaydet", type="primary", use_container_width=True):
                 save_path = os.path.join(SAVED_DIR, save_name + ".pkl")
                 with open(save_path, "wb") as f:
                     pickle.dump({
                         "name": save_name,
                         "clean_series": clean_series,
                         "sensor_metadata": sensor_metadata
                     }, f)
                 st.success("Analiz başarıyla kaydedildi! Sol menüden geri çağırabilirsiniz.")
                 
elif st.session_state.clean_series is None and not uploaded_files:
    st.info("👆 Lütfen analiz etmek istediğiniz EmotiBit (EA, AX, HR, T0, H0 vb.) veri dosyalarının tamamını seçip yukarıdaki alana sürükleyin.")
