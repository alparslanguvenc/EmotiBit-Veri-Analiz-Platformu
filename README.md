# EmotiBit EDA ve Çoklu Sensör Analiz Platformu

Bu proje, EmotiBit sensöründen elde edilen fizyolojik ve çevresel verileri (EDA, HR, İvmeölçer, Jiroskop, Sıcaklık vb.) tek bir zaman çizelgesi üzerinde senkronize edip etkileşimli olarak analiz etmenizi sağlayan kapsamlı bir web tabanlı gösterge panelidir (dashboard).

## 🚀 Özellikler

- **Çoklu Sensör Desteği:** EDA (Electrodermal Activity), Kalp Atışı (HR, BI), PPG, Hareket (AX, AY, AZ, vb.), Sıcaklık, Nem ve Batarya verilerini tek ekranda gösterebilme.
- **Otomatik Zaman Senkronizasyonu:** Farklı örnekleme hızlarına (sampling rates) sahip sensör verilerini otomatik olarak aynı zaman düzlemine (UTC veya relative) hizalar.
- **ArtifactZ ile Akıllı Temizlik:** Hareket (İvmeölçer) verisini hesaba katarak EDA sinyalindeki gürültüleri filtreler. SCR (Phasic) ve SCL (Tonic) bileşenlerini ayırır.
- **Kamera / Video Senkronizasyonu:** Kaydedilen gerçek bir video (deney / gözlem kamerası) ile grafikleri kilitler. Videoyu oynattığınızda grafiklerdeki imleç de eş zamanlı olarak hareket eder.
- **Geçmiş Analizleri Kaydetme:** Yaptığınız analizleri (.pkl) formatında kaydederek daha sonra sadece saniyeler içerisinde geri yükleyebilirsiniz.
- **GPX (Harita/Rota) Entegrasyonu:** Komoot veya akıllı saatlerden alınan GPX kayıtlarıyla sensör verilerini (Örn: stres) harita üzerinde konum ve zamanla ısı haritası olarak gösterir.
- **Keskin Hareket (Tap/Sarsıntı) Tespiti:** Videonuzla verinizi manuel olarak saniyesi saniyesine eşleştirebilmek için ivmeölçerden gelen ani vuruşları otomatik tespit eder.

## 🛠️ Kurulum

```bash
# Bağımlılıkları yükleyin
pip install -r requirements.txt

# (Ek olarak ArtifactZ ve Scientific hesaplamalar için SciPy gerekebilir)
pip install scipy
```

## 🎯 Kullanım

Uygulamayı başlatmak için terminal/CMD üzerinden projenin bulunduğu dizinde (eda_app klasöründe) şu komutu çalıştırın:

```bash
streamlit run app.py
```

Tarayıcınızda otomatik olarak (genelde `http://localhost:8501`) bir sekme açılacaktır.

### Veri Yükleme
EmotiBit cihazının hafıza kartından aldığınız kaydedilmiş tüm sensör dosyalarını (`.csv`) ve ayar dosyalarını (`.json`) topluca seçip uygulamanın dosya yükleme alanına sürükleyin.

## 🖼️ Ekran Görüntüleri ve Arayüz
*(Buraya daha sonra projenizin ekran görüntülerini veya bir demo GIF ekleyebilirsiniz.)*

## 📝 Lisans
Bu proje açık kaynaklı bir araç olarak sunulmaktadır. (MIT License / Özel Lisans - Burayı güncelleyebilirsiniz).
