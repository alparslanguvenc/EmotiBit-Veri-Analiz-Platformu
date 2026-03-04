import pandas as pd
import numpy as np
import neurokit2 as nk

def process_eda_artifactz(eda_signal, sampling_rate=15, accel_data=None):
    """
    EDA sinyalindeki gürültüyü temizler (ArtifactZ) ve Tonic / Phasic bileşenleri ayırır.
    
    Args:
        eda_signal (array-like): Ham EDA verisi (kiloOhm veya mikroSiemens cinsinden)
        sampling_rate (int): Sinyalin saniyedeki örneklem sayısı (Hz) (EmotiBit EDA genelde 15Hz'dir)
        accel_data (dict): İsteğe bağlı olarak ivmeölçer verileri {'x': array, 'y': array, 'z': array}
        
    Returns:
        pd.DataFrame: Temizlenmiş EDA sinyali, Tonic (SCL), Phasic (SCR) değerlerini içeren veri çerçevesi.
    """
    
    # NaN değerleri önceki değerle veya 0 ile dolduralım
    if isinstance(eda_signal, pd.Series):
        eda_signal_clean = eda_signal.interpolate().bfill().ffill().values
    else:
        eda_signal_clean = pd.Series(eda_signal).interpolate().bfill().ffill().values
        
    try:
        # Gerçek Ham veriyi (orijinal) saklayalım ki farklılık grafikte anlaşılabilsin
        original_raw = eda_signal_clean.copy()
        
        # Eğer İvmeölçer (Hareket) verisi gönderilmişse, ekstra akıllı temizleme (Motion Artifact Removal) yapalım
        if accel_data is not None:
            ax = pd.Series(accel_data.get('x', np.zeros(len(eda_signal_clean)))).interpolate().bfill().ffill().values
            ay = pd.Series(accel_data.get('y', np.zeros(len(eda_signal_clean)))).interpolate().bfill().ffill().values
            az = pd.Series(accel_data.get('z', np.zeros(len(eda_signal_clean)))).interpolate().bfill().ffill().values
            
            # 1. Hareketin Toplam Şiddetini Bulalım (Magnitude)
            magnitude = np.sqrt(ax**2 + ay**2 + az**2)
            
            # 2. Hareketteki anlık değişimleri (ani sarsıntıları) hesaplayalım
            motion_diff = np.abs(np.diff(magnitude, prepend=magnitude[0]))
            
            # 3. Sarsıntı eşiğini (threshold) belirleyelim. (Ortalama sarsıntının 2 standart sapma üstü)
            motion_threshold = np.mean(motion_diff) + (np.std(motion_diff) * 2)
            
            # 4. Ani sarsıntı olan noktaları tespit edelim
            artifact_indices = motion_diff > motion_threshold
            
            # 5. Sarsıntılı noktalardaki EDA verisini silelim (NaN) ve çevredeki düzgün veriye göre uyduralım (interpolate)
            if np.any(artifact_indices):
                eda_signal_clean[artifact_indices] = np.nan
                eda_signal_clean = pd.Series(eda_signal_clean).interpolate(method='linear').bfill().ffill().values

        
        # ArtifactZ Özel Ön-Temizleme (Aggressive Smoothing)
        # Sinyali daha pürüzsüz yapmak ve ufak hareket gürültülerini (artifact) silmek için
        # 1.5 saniyelik bir hareketli ortalama (rolling mean) filtresi uygulayalım.
        window_size = max(3, int(sampling_rate * 1.5))
        s_smoothed = pd.Series(eda_signal_clean).rolling(window=window_size, center=True, min_periods=1).mean().values
        
        # neurokit2 kullanarak düzeltilmiş sinyal üzerinden işle (Tonic/Phasic vb. çıkar)
        signals, info = nk.eda_process(s_smoothed, sampling_rate=sampling_rate)
        
        # Neurokit kendi işlemine giren veriyi 'Raw' sanıyor. Biz asıl ham veriyi üzerine yazalım 
        # ki arayüzde ham hali ile ArtifactZ ile temizlenmiş hali arasındaki fark net görülsün.
        signals["EDA_Raw"] = original_raw
        return signals
        
    except Exception as e:
        raise ValueError(f"Sinyal işleme sırasında bir hata oluştu: {str(e)}")

def estimate_sampling_rate(timestamps):
    """
    Zaman damgalarından örneklem frekansını (Hz) tahmin eeder.
    
    Args:
        timestamps (array-like): Saniye veya milisaniye cinsinden zaman damgaları.
    Returns:
        int: Tahmin edilen örneklem frekansı
    """
    # Zaman farklarının medyanını bulalım
    diffs = np.diff(timestamps)
    # 0 olan farkları atalım
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return 15 # Standart Emotibit EDA frekansını dönüyoruz yedek olarak
        
    median_diff = np.median(diffs)
    
    # Eğer değerler çok küçükse ve saniye cinsindense (ör: 0.066s = ~15Hz)
    sampling_rate = round(1.0 / median_diff)
    
    # Mantıksız bir değer çıkarsa standart değere sabitleyelim (EmotiBit genelde 15 veya 25 Hz verir)
    if sampling_rate <= 0 or sampling_rate > 1000:
        return 15
        
    return sampling_rate
