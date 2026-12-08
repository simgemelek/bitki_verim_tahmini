"""
Aşama 6: Akıllı Tahmin Aracı (Mini Uygulama)
Bitki / Ürün Verim Tahmini (Buğday Verimi — Regresyon)
Hazırlayan: Simge Melek Mercan

Kullanıcıdan ortalama sıcaklık (°C), sezonluk yağış (mm), gübre miktarı (kg/dekar)
ve toprak nem oranı (%) bilgilerini alır; eğitilmiş LinearRegression modeli ile
dekar başına beklenen buğday verimini (kg/dekar) tahmin eder ve tarımsal öneri üretir.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

OZELLIK_SUTUNLARI = ["sicaklik_c", "yagis_mm", "gubre_kg", "toprak_nem"]


def modeli_hazirla(csv_yolu: Path) -> tuple[LinearRegression, float]:
    """Veri setini temizler, LinearRegression modelini eğitir ve test R² skorunu döndürür."""
    df = pd.read_csv(csv_yolu)

    # Aşama 2 ile birebir tutarlı temizleme adımları
    df = df.dropna(subset=["verim_kg"]).copy()
    hatali_maske = (
        (df["yagis_mm"] < 0)
        | (df["toprak_nem"] < 0)
        | (df["toprak_nem"] > 100)
        | (df["gubre_kg"] < 0)
        | (df["verim_kg"] <= 0)
    )
    df = df[~hatali_maske].copy()

    for sutun in OZELLIK_SUTUNLARI:
        df[sutun] = df[sutun].fillna(df[sutun].median())

    X = df[OZELLIK_SUTUNLARI]
    y = df["verim_kg"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    test_r2 = float(model.score(X_test, y_test))
    return model, test_r2


def tahmin_et(
    model: LinearRegression,
    sicaklik_c: float,
    yagis_mm: float,
    gubre_kg: float,
    toprak_nem: float,
) -> str:
    """
    Verilen tarla ve iklim bilgileri için dekar başına buğday verimini tahmin eder
    ve okunaklı, tarımsal öneri içeren bir sonuç metni döndürür.
    """
    girdi = pd.DataFrame(
        [
            {
                "sicaklik_c": sicaklik_c,
                "yagis_mm": yagis_mm,
                "gubre_kg": gubre_kg,
                "toprak_nem": toprak_nem,
            }
        ]
    )

    tahmini_verim = max(0.0, float(model.predict(girdi)[0]))

    if tahmini_verim >= 460:
        seviye = "YÜKSEK VERİM"
        ozet = f"Mükemmel! Bu koşullarda dekar başına yaklaşık {tahmini_verim:.1f} kg buğday verimi beklenmektedir."
    elif tahmini_verim >= 340:
        seviye = "ORTA VERİM"
        ozet = f"Dengeli görünüm: Dekar başına yaklaşık {tahmini_verim:.1f} kg buğday verimi tahmin edilmektedir."
    else:
        seviye = "DÜŞÜK VERİM (RİSKLİ)"
        ozet = f"Dikkat! Kuraklık/girdi yetersizliği nedeniyle tahmini verim {tahmini_verim:.1f} kg/dekar ile düşük seviyededir."

    oneriler = []
    if yagis_mm < 360:
        oneriler.append("yağış düşük olduğu için destek sulama planlamanız")
    if gubre_kg < 22:
        oneriler.append("toprak analizi doğrultusunda gübrelemeyi 24–30 kg/dekar bandına çıkarmanız")
    if toprak_nem < 40:
        oneriler.append("toprak nemini koruyan malçlama veya damla sulama uygulamanız")
    if sicaklik_c > 24:
        oneriler.append("sıcaklık stresine dayanıklı buğday çeşidi ve erken ekim tercih etmeniz")

    if oneriler:
        ek_oneri = f" Verimi artırmak için {', '.join(oneriler)} önerilir."
    else:
        ek_oneri = " İklim ve tarla girdi dengesi oldukça idealdir; mevcut bakım planını koruyabilirsiniz."

    return (
        f"\n--- VERİM TAHMİN SONUCU ---\n"
        f"Girdiler : Sıcaklık={sicaklik_c}°C | Yağış={yagis_mm} mm | "
        f"Gübre={gubre_kg} kg/da | Toprak Nemi=%{toprak_nem}\n"
        f"Tahmin   : {tahmini_verim:.1f} kg/dekar ({seviye})\n"
        f"Yorum    : {ozet}{ek_oneri}\n"
        f"---------------------------"
    )


def sayi_al(mesaj: str, min_deger: float, max_deger: float) -> float:
    """Kullanıcıdan geçerli aralıkta sayısal değer alır."""
    while True:
        ham = input(mesaj).strip().replace(",", ".")
        try:
            deger = float(ham)
            if min_deger <= deger <= max_deger:
                return deger
            print(f"Lütfen {min_deger} ile {max_deger} arasında bir değer girin.")
        except ValueError:
            print("Geçersiz giriş! Lütfen sayısal bir değer girin (ör. 450).")


def uygulamayi_baslat() -> None:
    """Etkileşimli verim tahmin uygulamasının ana döngüsü."""
    csv_yolu = Path(__file__).parent / "veri_seti.csv"
    model, test_r2 = modeli_hazirla(csv_yolu)

    print("=" * 64)
    print("  AKILLI BİTKİ / BUĞDAY VERİM TAHMİN ARACI (MİNİ UYGULAMA)")
    print("  Hazırlayan: Simge Melek Mercan")
    print("=" * 64)
    print(f"Model hazır! (Doğrusal Regresyon | Test R² Skoru: {test_r2:.2f} / %{test_r2 * 100:.1f})")
    print("Tarla ve iklim verilerini girerek dekar başına verim tahmini alabilirsiniz.\n")

    while True:
        sicaklik = sayi_al("Ortalama yetişme dönemi sıcaklığı °C (10 - 35): ", 10, 35)
        yagis = sayi_al("Sezonluk toplam yağış miktarı mm (100 - 900): ", 100, 900)
        gubre = sayi_al("Kullanılan gübre miktarı kg/dekar (0 - 60): ", 0, 60)
        nem = sayi_al("Ortalama toprak nem oranı % (10 - 90): ", 10, 90)

        print(tahmin_et(model, sicaklik, yagis, gubre, nem))

        devam = input("\nBaşka bir tarla için tahmin yapmak ister misiniz? (e/h): ").strip().lower()
        if devam not in ("e", "evet", "y", "yes"):
            print("\nVerim tahmin aracı kapatılıyor. Bereketli hasatlar dileriz!")
            break
        print()


if __name__ == "__main__":
    uygulamayi_baslat()
