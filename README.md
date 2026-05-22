# EyeOS
İris takibi ve Makine Öğrenmesi ile temassız bilgisayar kontrol sistemi


Kontroller:
    İki göz kırpma            → Sol tık
    Sadece sağ göz kırpma     → Sağ tık
    Sol göz 2sn kapalı        → Sol tuş BASILI (drag modu)
      └─ Drag modunda mouse   → Sadece SAĞ iris ile hareket
      └─ Sol göz açılınca     → Tuş bırakılır

Kalibrasyon (program açılışında):
    9 noktaya sırayla bak, her birinde SPACE'e bas.
    Bu sayede senin iris hareket aralığın ölçülür.
    Ne kadar doğru bakarsan o kadar hassas çalışır.
    Model eğitimi yoktur, sadece min/max ölçümüdür.

Kurulum: pip install opencv-python mediapipe pyautogui numpy
Çıkış: q
