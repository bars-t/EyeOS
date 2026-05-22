"""
EyeOS – Model Eğitimi (model_egit.py)
─────────────────────────────────────────────────────────────────────
DEĞİŞİKLİKLER:
  • CSV ve model yolu artık script'in kendi dizininde (sabit path yok).
  • Sınıf dağılımı ve her sınıf için ayrı precision/recall gösterilir.
  • EAR eşik önerileri otomatik hesaplanır ve ekrana yazdırılır
    (eyeos_v2.py'deki EAR_TH değerini ayarlamak için kullanabilirsin).
─────────────────────────────────────────────────────────────────────
"""

import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# ── YOLLAR ───────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
CSV_YOLU     = os.path.join(SCRIPT_DIR, "eyeos_veri.csv")
MODEL_CIKTISI = os.path.join(SCRIPT_DIR, "eyeos_model.pkl")
# ─────────────────────────────────────────────────────────────────────

ETIKET_ADLARI = {0: "Normal", 1: "Sol Kapali", 2: "Sag Kapali", 3: "Ikisi Birden"}


def main():
    # 1) Veri yükle
    if not os.path.exists(CSV_YOLU):
        print(f"HATA: CSV bulunamadı → {CSV_YOLU}")
        return

    df = pd.read_csv(CSV_YOLU)
    print(f"\n── Veri Yüklendi ──────────────────────────")
    print(f"Toplam kayıt : {len(df)}")
    print("Sınıf dağılımı:")
    for lbl, cnt in df['Etiket'].value_counts().sort_index().items():
        print(f"  [{lbl}] {ETIKET_ADLARI.get(lbl,'?')}: {cnt} kayıt")

    # 2) Özellikler ve etiket
    X = df[['Sol_EAR', 'Sag_EAR']].values
    y = df['Etiket'].values

    # 3) EAR istatistikleri → EAR_TH önerisi
    print("\n── EAR İstatistikleri ─────────────────────")
    for lbl in sorted(np.unique(y)):
        mask = y == lbl
        sol = X[mask, 0]
        sag = X[mask, 1]
        print(f"  [{lbl}] {ETIKET_ADLARI.get(lbl,'?')}: "
              f"Sol EAR ort={sol.mean():.3f} std={sol.std():.3f} | "
              f"Sag EAR ort={sag.mean():.3f} std={sag.std():.3f}")

    # Önerilen EAR eşiği: normal ortalaması - 2*std
    normal_mask = y == 0
    if normal_mask.sum() > 0:
        sol_th = X[normal_mask, 0].mean() - 2 * X[normal_mask, 0].std()
        sag_th = X[normal_mask, 1].mean() - 2 * X[normal_mask, 1].std()
        onerilen = round((sol_th + sag_th) / 2, 3)
        print(f"\n  ★ Önerilen EAR_TH → eyeos_v2.py içinde EAR_TH = {onerilen}")

    # 4) Eğit / Test böl
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5) Model eğit
    model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    # 6) Sonuçlar
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n── Test Sonuçları ─────────────────────────")
    print(f"Doğruluk (test seti) : %{acc*100:.1f}")

    # Çapraz doğrulama
    cv_scores = cross_val_score(model, X, y, cv=min(5, min(np.bincount(y.astype(int)))), scoring='accuracy')
    print(f"Çapraz doğrulama     : %{cv_scores.mean()*100:.1f} ± {cv_scores.std()*100:.1f}")

    print("\nDetaylı rapor:")
    target_names = [ETIKET_ADLARI.get(i, str(i)) for i in sorted(np.unique(y))]
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("Karışıklık matrisi:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    # 7) Modeli kaydet
    joblib.dump(model, MODEL_CIKTISI)
    print(f"\nModel kaydedildi → {MODEL_CIKTISI}")
    print("eyeos_v2.py ve test.py bu dosyayı kullanacak.\n")


if __name__ == "__main__":
    main()