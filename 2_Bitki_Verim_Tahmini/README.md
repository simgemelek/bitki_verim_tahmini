# Uçtan Uca Yapay Zeka Projesi: Veriden Tahmine
## Bitki / Ürün Verim Tahmini (Buğday Verimi — Regresyon)

**Hazırlayan:** Simge Melek Mercan  
**Program:** Yapay Zeka İçin Basitleştirilmiş Python  
**Problem Türü:** Regresyon (`verim_kg` — kg/dekar tahmini)  
**Araçlar:** Python, Google Colab, Pandas, NumPy, Matplotlib, scikit-learn  

---

## Proje Özeti
Bu proje, bir tarlanın yetişme dönemindeki **ortalama sıcaklık (°C)**, **sezonluk toplam yağış (mm)**, **kullanılan gübre miktarı (kg/dekar)** ve **toprak nem oranı (%)** bilgilerinden dekar başına buğday verimini (`kg/dekar`) tahmin eden uçtan uca bir yapay zeka uygulamasıdır.

### Öne Çıkan Sonuçlar
- **Veri Seti:** 64 ham tarım parseli → temizleme (`dropna`, hatalı ölçüm filtresi, `fillna`) sonrası **60 temiz parsel**.
- **Model:** `LinearRegression()` — 45 eğitim (%75) / 15 test (%25).
- **Performans:** Eğitim $R^2$ **0,959 (%95,9)** | Test $R^2$ **0,960 (%96,0)** | MAE **12,19 kg/dekar** | RMSE **16,72 kg/dekar**.
- **En Belirleyici Etken:** Sezonluk yağış (`r = +0,925`, 1 SD değişimde `+59,0 kg/da`), ardından gübre (`+25,7 kg/da`) ve sıcaklık (`-25,4 kg/da`).

---

## Dosya ve Teslim Yapısı

| Dosya / Klasör | Açıklama | Karşıladığı Aşama |
| :--- | :--- | :--- |
| `veri_seti.csv` | Ham tarım veri seti (64 parsel; eksik ve hatalı kayıtlar dahil) | Aşama 2 |
| `bitki_verim_tahmini.ipynb` | Düzenli, yorumlu, çalıştırılmış Google Colab not defteri | Aşama 1–7 |
| `proje_analiz.py` | Veri temizleme, EDA, grafik üretimi ve model değerlendirme betiği | Aşama 2–5 |
| `tahmin_araci.py` | Kullanıcıdan `input()` ile veri alan Akıllı Verim Tahmin Aracı | Aşama 6 |
| `ornek_calistirma_ciktisi.txt` | Mini uygulamanın örnek çalıştırma çıktı metni | Aşama 6 |
| `proje_raporu.pdf` / `.md` | 1 sayfalık kısa proje raporu (problem, veri, model, sonuç, çıkarım) | Aşama 7 |
| `bitki_verim_tahmini_sunum.pptx` | 5 slaytlık proje sunumu (grafikler gömülü) | Aşama 7 |
| `grafikler/` | Matplotlib ile üretilmiş 3 yüksek çözünürlüklü PNG grafik | Aşama 3 & 5 |

---

## Nasıl Çalıştırılır?

### 1. Google Colab Üzerinde (Teslim Linki İçin)
1. [Google Colab](https://colab.research.google.com/) adresini açın.
2. **Dosya → Not defteri yükle** seçeneğinden `bitki_verim_tahmini.ipynb` dosyasını yükleyin.
3. **Çalışma Zamanı → Tümünü çalıştır** ile çalıştırın (`veri_seti.csv` otomatik oluşturulur).
4. Sağ üstteki **Paylaş** düğmesinden bağlantı linkini alın.

### 2. Yerel Bilgisayarda (PowerShell)
```powershell
.venv\Scripts\python.exe proje_analiz.py
.venv\Scripts\python.exe tahmin_araci.py
```
