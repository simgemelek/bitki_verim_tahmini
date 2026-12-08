"""
Uçtan Uca Yapay Zeka Projesi: Veriden Tahmine
Konu: Bitki / Ürün Verim Tahmini (Buğday Verimi — Regresyon)
Hazırlayan: Simge Melek Mercan

Bu betik projenin tüm analiz aşamalarını (veri temizleme, keşifçi veri analizi,
görselleştirme, LinearRegression modeli eğitimi, değerlendirme ve yeni senaryo
tahminleri) uçtan uca çalıştırır ve grafikleri 'grafikler/' klasörüne kaydeder.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CCCCCC"
plt.rcParams["axes.linewidth"] = 0.8

OZELLIK_SUTUNLARI = ["sicaklik_c", "yagis_mm", "gubre_kg", "toprak_nem"]


def veri_yukle_ve_temizle(csv_yolu: str) -> pd.DataFrame:
    """Ham veri setini okur, eksik ve hatalı değerleri tespit edip temizler."""
    print("=" * 68)
    print("AŞAMA 2: VERİ TOPLAMA VE HAZIRLAMA")
    print("=" * 68)

    df = pd.read_csv(csv_yolu)
    print(f"Ham veri boyutu (satır, sütun): {df.shape}")
    print("\nİlk 5 satır (ham veri):")
    print(df.head())

    print("\nEksik değer sayıları (temizleme öncesi):")
    print(df.isnull().sum())

    # 1) Hedef değişkeni (verim_kg) boş olan satırları sil (dropna)
    hedef_eksik = int(df["verim_kg"].isnull().sum())
    df = df.dropna(subset=["verim_kg"]).copy()
    print(f"\n-> Hedef sütunu boş olan {hedef_eksik} satır silindi (dropna).")

    # 2) Mantık dışı / hatalı kayıtları tespit et ve çıkar
    # Yağış >= 0, toprak nemi 0-100 arası, gübre >= 0 olmalıdır
    hatali_maske = (
        (df["yagis_mm"] < 0)
        | (df["toprak_nem"] < 0)
        | (df["toprak_nem"] > 100)
        | (df["gubre_kg"] < 0)
        | (df["verim_kg"] <= 0)
    )
    hatali = df[hatali_maske]
    print(f"-> Hatalı/mantık dışı {len(hatali)} kayıt tespit edildi ve çıkarıldı:")
    for _, s in hatali.iterrows():
        print(f"   * {s['parsel_id']}: yagis_mm={s['yagis_mm']}, toprak_nem={s['toprak_nem']}")
    df = df[~hatali_maske].copy()

    # 3) Sayısal özelliklerdeki eksik değerleri medyan ile doldur (fillna)
    for sutun in OZELLIK_SUTUNLARI:
        if df[sutun].isnull().any():
            medyan = df[sutun].median()
            adet = int(df[sutun].isnull().sum())
            df[sutun] = df[sutun].fillna(medyan)
            print(f"-> '{sutun}' sütunundaki {adet} eksik değer medyan ({medyan:.1f}) ile dolduruldu (fillna).")

    # 4) Kategorik 'bolge' sütunundaki eksik değeri mod ile doldur (fillna)
    if df["bolge"].isnull().any():
        mod_deger = df["bolge"].mode()[0]
        adet = int(df["bolge"].isnull().sum())
        df["bolge"] = df["bolge"].fillna(mod_deger)
        print(f"-> 'bolge' sütunundaki {adet} eksik değer mod ('{mod_deger}') ile dolduruldu (fillna).")

    # EDA için verim düzeyi kategorisi ekle
    df["verim_duzeyi"] = pd.cut(
        df["verim_kg"],
        bins=[0, 340, 460, 1000],
        labels=["Düşük (<340)", "Orta (340-460)", "Yüksek (>460)"],
    )

    print(f"\nTemizlenmiş veri boyutu (satır, sütun): {df.shape}")
    print("Temizleme sonrası eksik değer toplamı:", int(df.isnull().sum().sum()))
    return df.reset_index(drop=True)


def kesifci_analiz_ve_grafikler(df: pd.DataFrame, grafik_klasoru: Path) -> None:
    """Özet istatistikleri hesaplar ve Matplotlib ile 2 EDA grafiği üretir."""
    print("\n" + "=" * 68)
    print("AŞAMA 3: KEŞİFÇİ VERİ ANALİZİ (EDA) VE GÖRSELLEŞTİRME")
    print("=" * 68)

    grafik_klasoru.mkdir(parents=True, exist_ok=True)
    analiz_sutunlari = OZELLIK_SUTUNLARI + ["verim_kg"]

    print("\nÖzet İstatistikler (describe):")
    print(df[analiz_sutunlari].describe().round(2))

    print("\nBölge Dağılımı (value_counts):")
    print(df["bolge"].value_counts())

    print("\nVerim Düzeyi Dağılımı (value_counts):")
    print(df["verim_duzeyi"].value_counts())

    print("\nBölgelere Göre Ortalamalar (groupby):")
    bolge_ort = df.groupby("bolge")[analiz_sutunlari].mean().round(2)
    print(bolge_ort)

    print("\nVerim Düzeyine Göre Ortalamalar (groupby):")
    seviye_ort = df.groupby("verim_duzeyi", observed=False)[analiz_sutunlari].mean().round(2)
    print(seviye_ort)

    print("\nÖzelliklerin Verimle Korelasyonu (corr):")
    print(df[analiz_sutunlari].corr()["verim_kg"].round(3))

    # --- GRAFİK 1: Dağılım Grafiği (Scatter) — Yağış vs. Verim (Renk: Gübre) ---
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    sc = ax.scatter(
        df["yagis_mm"],
        df["verim_kg"],
        c=df["gubre_kg"],
        cmap="YlGn",
        s=90,
        alpha=0.9,
        edgecolors="#1B4332",
        linewidth=0.7,
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Gübre Miktarı (kg/dekar)", fontsize=10)

    # Doğrusal eğilim çizgisi
    egim, kesim = np.polyfit(df["yagis_mm"], df["verim_kg"], 1)
    x_cizgi = np.linspace(df["yagis_mm"].min(), df["yagis_mm"].max(), 100)
    ax.plot(
        x_cizgi,
        egim * x_cizgi + kesim,
        color="#C85A32",
        linestyle="--",
        linewidth=2.0,
        label=f"Eğilim Çizgisi (r = {df['yagis_mm'].corr(df['verim_kg']):.2f})",
    )

    ax.set_title("Sezonluk Yağış ve Gübre Miktarına Göre Buğday Verimi", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Sezonluk Toplam Yağış (mm)", fontsize=11)
    ax.set_ylabel("Buğday Verimi (kg/dekar)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#DDDDDD")
    plt.tight_layout()
    plt.savefig(grafik_klasoru / "1_yagis_gubre_verim_dagilim.png")
    plt.close()

    # --- GRAFİK 2: Çubuk Grafik (Bar) — Bölgeler ve Verim Düzeyi ---
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.7), dpi=150)

    bolge_sira = bolge_ort["verim_kg"].sort_values(ascending=False)
    etiket_map = {"Trakya": "Trakya", "Ege": "Ege", "Ic_Anadolu": "İç Anadolu"}
    x_etiket = [etiket_map.get(b, b) for b in bolge_sira.index]

    bars1 = axes[0].bar(x_etiket, bolge_sira.values, color=["#1B4332", "#40916C", "#D4A017"], width=0.52)
    axes[0].set_title("Bölgelere Göre Ortalama Verim (kg/dekar)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Ortalama Verim (kg/dekar)", fontsize=10)
    axes[0].set_ylim(0, max(bolge_sira.values) + 85)
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)
    for b in bars1:
        h = b.get_height()
        axes[0].annotate(
            f"{h:.0f} kg",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    seviyeler = ["Düşük (<340)", "Orta (340-460)", "Yüksek (>460)"]
    gubre_ort = [seviye_ort.loc[s, "gubre_kg"] for s in seviyeler]
    nem_ort = [seviye_ort.loc[s, "toprak_nem"] for s in seviyeler]
    x2 = np.arange(len(seviyeler))
    gen = 0.35

    b_gub = axes[1].bar(x2 - gen / 2, gubre_ort, gen, label="Gübre (kg/da)", color="#2D6A4F")
    b_nem = axes[1].bar(x2 + gen / 2, nem_ort, gen, label="Toprak Nemi (%)", color="#D4A017")
    axes[1].set_title("Verim Düzeyine Göre Gübre ve Toprak Nemi", fontsize=11.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(["Düşük\n(<340)", "Orta\n(340-460)", "Yüksek\n(>460)"], fontsize=9.5)
    axes[1].set_ylabel("Ortalama Değer", fontsize=10)
    axes[1].set_ylim(0, max(nem_ort) + 14)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)
    axes[1].legend()

    for grup in (b_gub, b_nem):
        for b in grup:
            h = b.get_height()
            axes[1].annotate(
                f"{h:.1f}",
                xy=(b.get_x() + b.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle("Keşifçi Veri Analizi: Bölgesel ve Girdi Bazlı Karşılaştırma", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(grafik_klasoru / "2_bolgelere_gore_verim.png", bbox_inches="tight")
    plt.close()

    print("\nGrafikler oluşturuldu: 1_yagis_gubre_verim_dagilim.png, 2_bolgelere_gore_verim.png")


def model_egit_ve_degerlendir(df: pd.DataFrame, grafik_klasoru: Path) -> LinearRegression:
    """LinearRegression modelini eğitir, değerlendirir ve değerlendirme grafiğini çizer."""
    print("\n" + "=" * 68)
    print("AŞAMA 4 & 5: MODEL KURMA, EĞİTME VE DEĞERLENDİRME")
    print("=" * 68)

    X = df[OZELLIK_SUTUNLARI]
    y = df["verim_kg"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    print(f"Eğitim verisi boyutu -> X_train: {X_train.shape}, y_train: {y_train.shape}")
    print(f"Test verisi boyutu   -> X_test:  {X_test.shape}, y_test:  {y_test.shape}")

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_r2 = model.score(X_train, y_train)
    test_r2 = model.score(X_test, y_test)
    r2_check = r2_score(y_test, y_test_pred)
    mae = mean_absolute_error(y_test, y_test_pred)
    rmse = root_mean_squared_error(y_test, y_test_pred)

    print(f"\nEğitim Başarısı (Train R² / model.score) : {train_r2:.4f} (%{train_r2 * 100:.1f})")
    print(f"Test Başarısı   (Test  R² / model.score) : {test_r2:.4f} (%{test_r2 * 100:.1f})")
    print(f"r2_score doğrulaması                     : {r2_check:.4f}")
    print(f"Ortalama Mutlak Hata (MAE)               : {mae:.2f} kg/dekar")
    print(f"Kök Ortalama Kare Hata (RMSE)            : {rmse:.2f} kg/dekar")

    print("\nÖğrenilen Doğrusal Regresyon Katsayıları:")
    print(f"  Sabit Terim (Intercept): {model.intercept_:.2f}")
    for ad, katsayi in zip(OZELLIK_SUTUNLARI, model.coef_):
        print(f"  {ad:15s}: {katsayi:+.3f} kg/dekar")

    # Standartlaştırılmış etkiler (özellik önem karşılaştırması için)
    std_etki = pd.Series(
        model.coef_ * X_train.std().values,
        index=["Sıcaklık (°C)", "Yağış (mm)", "Gübre (kg/da)", "Toprak Nemi (%)"],
    )
    print("\nStandart Sapma Başına Verim Etkisi (kg/dekar):")
    print(std_etki.round(2))

    # --- GRAFİK 3: Gerçek vs. Tahmin & Standartlaştırılmış Özellik Etkisi ---
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), dpi=150)

    # Sol panel: Gerçek vs. Tahmin
    axes[0].scatter(y_test, y_test_pred, c="#2D6A4F", s=85, alpha=0.9, edgecolors="white", linewidth=0.7, label="Test Parselleri (n=15)")
    min_v = min(y_test.min(), y_test_pred.min()) - 15
    max_v = max(y_test.max(), y_test_pred.max()) + 15
    axes[0].plot([min_v, max_v], [min_v, max_v], color="#C85A32", linestyle="--", linewidth=1.8, label="İdeal Tahmin (Gerçek = Tahmin)")
    axes[0].set_title(f"Gerçek vs. Tahmin Edilen Verim (Test R² = {test_r2:.2f})", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Gerçek Verim (kg/dekar)", fontsize=10)
    axes[0].set_ylabel("Tahmin Edilen Verim (kg/dekar)", fontsize=10)
    axes[0].set_xlim(min_v, max_v)
    axes[0].set_ylim(min_v, max_v)
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(loc="upper left", fontsize=8.8)

    # Sağ panel: Standartlaştırılmış Özellik Etkileri
    siralama = std_etki.sort_values()
    bar_renk = ["#C85A32" if v < 0 else "#2D6A4F" for v in siralama.values]
    bars = axes[1].barh(siralama.index, siralama.values, color=bar_renk, height=0.55)
    axes[1].axvline(0, color="#555555", linewidth=0.9)
    axes[1].set_title("Özelliklerin Verime Göreli Etkisi (1 SD Değişim)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Verim Değişimi (kg/dekar)", fontsize=10)
    axes[1].set_xlim(min(siralama.values) - 28, max(siralama.values) + 25)
    axes[1].grid(axis="x", linestyle=":", alpha=0.5)
    for b in bars:
        w = b.get_width()
        axes[1].annotate(
            f"{w:+.1f} kg",
            xy=(w, b.get_y() + b.get_height() / 2),
            xytext=(4 if w >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if w >= 0 else "right",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(grafik_klasoru / "3_gercek_vs_tahmin_ve_etki.png", bbox_inches="tight")
    plt.close()
    print("Grafik oluşturuldu: 3_gercek_vs_tahmin_ve_etki.png")

    # En az 3 yeni örnek (4 tarla senaryosu) için tahmin tablosu
    print("\nYeni Tarla Senaryoları İçin Tahmin Tablosu:")
    yeni_senaryolar = pd.DataFrame(
        [
            {"Senaryo": "Verimli / İdeal Sezon",    "sicaklik_c": 18.0, "yagis_mm": 580, "gubre_kg": 34.0, "toprak_nem": 62},
            {"Senaryo": "Kurak ve Sıcak Sezon",     "sicaklik_c": 25.5, "yagis_mm": 250, "gubre_kg": 14.0, "toprak_nem": 29},
            {"Senaryo": "Dengeli / Ortalama Tarla", "sicaklik_c": 20.5, "yagis_mm": 430, "gubre_kg": 24.0, "toprak_nem": 49},
            {"Senaryo": "Yüksek Gübre / Az Yağış",  "sicaklik_c": 23.0, "yagis_mm": 300, "gubre_kg": 36.0, "toprak_nem": 36},
        ]
    )

    tahminler = model.predict(yeni_senaryolar[OZELLIK_SUTUNLARI])
    yeni_senaryolar["Tahmini_Verim(kg/da)"] = np.round(tahminler, 1)
    yeni_senaryolar["Degerlendirme"] = [
        "Yüksek Verim" if t >= 460 else ("Orta Verim" if t >= 340 else "Düşük Verim (Riskli)")
        for t in tahminler
    ]
    print(yeni_senaryolar.to_string(index=False))

    return model


if __name__ == "__main__":
    proje_dizini = Path(__file__).parent
    temiz_df = veri_yukle_ve_temizle(str(proje_dizini / "veri_seti.csv"))
    kesifci_analiz_ve_grafikler(temiz_df, proje_dizini / "grafikler")
    model_egit_ve_degerlendir(temiz_df, proje_dizini / "grafikler")
