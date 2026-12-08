# Uçtan Uca Yapay Zeka Projesi — Kısa Proje Raporu (1 Sayfa)

**Hazırlayan:** Simge Melek Mercan  
**Proje Adı:** Bitki / Ürün Verim Tahmini (Buğday Verimi — Veriden Tahmine)  
**Alan / Problem Türü:** Tarım ve Gıda Güvenliği / Regresyon (Sürekli Sayısal Tahmin)  
**Araçlar:** Python, Google Colab, Pandas, NumPy, Matplotlib, scikit-learn  

---

## 1. Problem Tanımı ve Gerekçe
**Problem Cümlesi:** *"Bir tarlanın yetişme dönemindeki ortalama sıcaklık (°C), sezonluk toplam yağış (mm), kullanılan gübre miktarı (kg/dekar) ve toprak nem oranı (%) bilgilerinden dekar başına buğday verimini (kg/dekar) tahmin et."*

**Önemi:** İklim değişkenliği ve artan gübre/sulama maliyetleri karşısında hasat öncesi verimi öngörebilmek; çiftçilere, ziraat mühendislerine ve tarım kooperatiflerine doğrudan katkı sağlar. Dekar başına beklenen verimin önceden tahmin edilmesi; kuraklık riski taşıyan tarlalara zamanında destek sulama planlanmasına, gübre kaynaklarının verimli kullanılmasına ve depolama/lojistik planlamasının doğru yapılmasına imkân tanır.

---

## 2. Veri Seti, Temizleme ve Keşifçi Veri Analizi (EDA)
- **Veri Hazırlama:** `veri_seti.csv` ham olarak **64 tarım parseli, 7 sütun** içerir. Hedef sütunu (`verim_kg`) boş olan 2 kayıt (`dropna`) ve mantık dışı 2 kayıt (`yagis_mm=-120`, `toprak_nem=145`) çıkarıldı; sayısal özelliklerdeki 3 eksik değer medyanla, kategorik `bolge` sütunundaki 1 eksik değer modla (`fillna`) tamamlandı. Sonuçta **60 temiz parsel** elde edildi.
- **Bölgelere Göre Ortalama Verim (`groupby`):** Trakya **521,1 kg/da** (549,7 mm yağış), Ege **427,1 kg/da** (444,6 mm yağış), İç Anadolu **311,3 kg/da** (312,6 mm yağış).
- **Verimle Korelasyonlar:** Sezonluk Yağış (**r = +0,925**), Toprak Nemi (**r = +0,785**), Gübre Miktarı (**r = +0,735**), Ortalama Sıcaklık (**r = -0,667**).

---

## 3. Model ve Değerlendirme Sonuçları
- **Model ve Bölünme:** Sürekli sayısal tahmin için yorumlanabilir `LinearRegression()` modeli seçildi. Veri **45 eğitim (%75)** ve **15 test (%25)** parseline ayrıldı (`random_state=42`).
- **Başarı Metrikleri:** Eğitim $R^2$ **0,959 (%95,9)**, Test $R^2$ (`model.score`) **0,960 (%96,0)**, Ortalama Mutlak Hata (**MAE**) **12,19 kg/dekar**, **RMSE** **16,72 kg/dekar**.
- **Öğrenilen Katsayılar:** Sabit = `234,24` | Yağış: `+0,505` kg/mm | Gübre: `+3,633` kg/kg | Toprak Nemi: `+1,029` kg/% | Sıcaklık: `-8,424` kg/°C.

### Yeni Tarla Senaryoları İçin Tahmin Tablosu
| Tarla Senaryosu | Sıcaklık (°C) | Yağış (mm) | Gübre (kg/da) | Toprak Nemi (%) | Tahmini Verim | Değerlendirme |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Verimli / İdeal Sezon | 18,0 | 580 | 34,0 | %62 | **563,1 kg/da** | Yüksek Verim |
| Kurak ve Sıcak Sezon | 25,5 | 250 | 14,0 | %29 | **226,5 kg/da** | Düşük Verim (Riskli) |
| Dengeli / Ortalama Tarla | 20,5 | 430 | 24,0 | %49 | **416,5 kg/da** | Orta Verim |
| Yüksek Gübre / Az Yağış | 23,0 | 300 | 36,0 | %36 | **360,0 kg/da** | Orta Verim |

---

## 4. Çıkarım, Güvenilirlik ve Geliştirme Önerileri
- **Aşırı Öğrenme (Overfitting) Değerlendirmesi:** Eğitim (%95,9) ve test (%96,0) $R^2$ skorlarının neredeyse birebir örtüşmesi, modelde aşırı öğrenme yaşanmadığını ve yeni tarlalar için dengeli genelleme yaptığını göstermektedir.
- **Zayıf Yönler ve Sınırlar:** Doğrusal model aşırı gübreleme veya aşırı yağışın yol açabileceği doğrusal olmayan verim düşüşlerini yakalayamaz; ayrıca toprak pH'ı, tohum türü ve don/dolu olayları henüz veri setinde yer almamaktadır.
- **Mini Uygulama ve İyileştirmeler:** `tahmin_araci.py` ve Colab not defterindeki `tahmin_et()` fonksiyonu kullanıcı girdilerinden anında kg/dekar tahmini ve tarımsal öneri üretir. İlerleyen çalışmalarda 300+ gerçek parsel kaydı, toprak pH/tohum türü eklenmesi ve Random Forest / Polinom Regresyon kıyaslaması ile model daha da güçlendirilebilir.
