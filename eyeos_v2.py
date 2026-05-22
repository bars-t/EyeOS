"""
EyeOS v6 – BL242 Görüntü İşleme Ödev 4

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
"""

import cv2, mediapipe as mp, numpy as np, pyautogui, time

# ── AYARLAR ──────────────────────────────────────────────
SMOOTH    = 0.35   # Yumuşatma: artır=stabil/yavaş, azalt=hızlı/titrek
DEAD      = 0.08   # Ölü bölge: küçük iris hareketlerini yoksay
EAR_TH    = 0.21   # Göz kapalı eşiği (azalt=daha az hassas)
BLINK_MIN = 0.05   # Geçerli kırpma min süresi (sn)
BLINK_MAX = 0.38   # Geçerli kırpma max süresi (sn)
HOLD_T    = 2.0    # Drag için sol gözün kapalı kalma süresi (sn)
DEBOUNCE  = 0.40   # İki eylem arasındaki minimum bekleme (sn)

pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0
SW, SH = pyautogui.size()

# ── MEDİAPİPE ────────────────────────────────────────────
face_mesh = mp.solutions.face_mesh.FaceMesh(
    max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Landmark indeksleri
L_IRIS=468; R_IRIS=473
L_IN=33; L_OUT=133; L_TOP=159; L_BOT=145
R_IN=263; R_OUT=362; R_TOP=386; R_BOT=374

# ── YARDIMCI FONKSİYONLAR ────────────────────────────────
def get_offset(lms, iris, inn, out, top, bot):
    """İrisin göz çerçevesi içindeki göreceli konumu (-1…+1)"""
    ix, iy = lms[iris].x, lms[iris].y
    cx = (lms[inn].x + lms[out].x) / 2
    cy = (lms[top].y + lms[bot].y) / 2
    hw = abs(lms[out].x - lms[inn].x) / 2
    hh = abs(lms[bot].y - lms[top].y) / 2
    return (ix-cx)/hw if hw else 0, (iy-cy)/hh if hh else 0

def get_ear(lms, top, bot, inn, out):
    """Eye Aspect Ratio – göz açıklığı (düşük = kapalı)"""
    v = abs(lms[top].y - lms[bot].y)
    h = abs(lms[inn].x - lms[out].x)
    return v/h if h else 0

def iris_to_screen(ox, oy, cal):
    """
    İris offsetini (ox, oy) kalibrasyona göre ekran koordinatına çevirir.
    cal = (ox_min, ox_max, oy_min, oy_max)
    X ekseni ters çevrilir çünkü kamera flip yapılıyor.
    """
    ox_min, ox_max, oy_min, oy_max = cal
    tx = int(np.interp(ox, [ox_min, ox_max], [ 0,SW]))
    ty = int(np.interp(oy, [oy_min, oy_max], [SH, 0]))
    return int(np.clip(tx,0,SW-1)), int(np.clip(ty,0,SH-1))

# ── KALİBRASYON ──────────────────────────────────────────
# Ekranın 9 noktası — (x_oran, y_oran) formatında
# Örn: (0.1, 0.1) = sol üst köşe, (0.5, 0.5) = merkez
CALIB_PTS = [
    (0.1,0.1),(0.5,0.1),(0.9,0.1),
    (0.1,0.5),(0.5,0.5),(0.9,0.5),
    (0.1,0.9),(0.5,0.9),(0.9,0.9),
]

def run_calibration(cap):
    """
    Kalibrasyon mantığı:
      1) Her noktada kullanıcıya "buraya bak" denir
      2) SPACE'e basılınca o anki iris offset değeri kaydedilir
      3) 9 noktanın tamamı bitince iris'in min/max X ve Y değerleri hesaplanır
      4) Bu min/max, sonradan iris_to_screen() içinde np.interp'e verilir
         → iris en solda → fare en solda, en sağda → fare en sağda olur
    Tekrar kalibrasyon: programı yeniden başlat.
    """
    print("Kalibrasyon: Her noktaya bakıp SPACE'e bas. Çıkmak için q.")
    collected = []  # [(ox, oy), ...]  her noktada ölçülen iris offsetleri
    idx = 0
    CW, CH = 900, 600   # kalibrasyon penceresi boyutu

    while idx < len(CALIB_PTS):
        ok, frame = cap.read()
        if not ok: continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = face_mesh.process(rgb)

        # Siyah arka plan
        scr = np.zeros((CH, CW, 3), dtype=np.uint8)

        # Tüm noktaları çiz
        for i,(px,py) in enumerate(CALIB_PTS):
            sx,sy = int(px*CW), int(py*CH)
            if i < idx:
                cv2.circle(scr,(sx,sy),10,(0,200,0),-1)        # tamamlandı: yeşil
            elif i == idx:
                r = int(14 + 4*np.sin(time.time()*5))
                cv2.circle(scr,(sx,sy),r,(0,150,255),3)        # aktif: titreşen mavi
                cv2.circle(scr,(sx,sy),5,(0,220,255),-1)
            else:
                cv2.circle(scr,(sx,sy),8,(70,70,70),1)         # bekliyor: gri

        # Yüz durumu ve yönlendirme
        face_ok = res.multi_face_landmarks is not None
        renk = (0,255,0) if face_ok else (0,0,255)
        durum = "Yuz algilandi ✓" if face_ok else "YUZ BULUNAMADI - kameraya bak!"
        cv2.putText(scr, durum,(20,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,renk,2)
        cv2.putText(scr, f"Nokta {idx+1}/9 — Noktaya bak, sonra SPACE'e bas",
                    (20,CH-20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(200,200,200),1)

        if face_ok:
            lms = res.multi_face_landmarks[0].landmark
            ox,oy = get_offset(lms,L_IRIS,L_IN,L_OUT,L_TOP,L_BOT)
            ox2,oy2 = get_offset(lms,R_IRIS,R_IN,R_OUT,R_TOP,R_BOT)
            ox,oy = (ox+ox2)/2, (oy+oy2)/2
            cv2.putText(scr,f"iris offset  X:{ox:+.3f}  Y:{oy:+.3f}",
                        (20,58),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,255),1)

        cv2.imshow("EyeOS Kalibrasyon", scr)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' ') and face_ok:
            lms = res.multi_face_landmarks[0].landmark
            ox,oy = get_offset(lms,L_IRIS,L_IN,L_OUT,L_TOP,L_BOT)
            ox2,oy2 = get_offset(lms,R_IRIS,R_IN,R_OUT,R_TOP,R_BOT)
            collected.append(((ox+ox2)/2, (oy+oy2)/2))
            print(f"  [{idx+1}/9] kaydedildi: X={collected[-1][0]:+.3f} Y={collected[-1][1]:+.3f}")
            idx += 1
        elif key == ord('q'):
            cv2.destroyWindow("EyeOS Kalibrasyon")
            return None

    cv2.destroyWindow("EyeOS Kalibrasyon")

    # Min/max hesapla
    xs = [c[0] for c in collected]
    ys = [c[1] for c in collected]
    ox_min,ox_max = min(xs),max(xs)
    oy_min,oy_max = min(ys),max(ys)

    # Güvenlik: aralık çok küçükse default kullan
    if ox_max-ox_min < 0.05: ox_min,ox_max = -0.22,0.22
    if oy_max-oy_min < 0.03: oy_min,oy_max = -0.16,0.16

    print(f"Kalibrasyon tamam → X:[{ox_min:.3f},{ox_max:.3f}]  Y:[{oy_min:.3f},{oy_max:.3f}]")
    return ox_min, ox_max, oy_min, oy_max

# ── BAŞLAT ───────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cal = run_calibration(cap)
if cal is None:
    cap.release(); exit()

# ── DURUM DEĞİŞKENLERİ ───────────────────────────────────
cx, cy  = SW//2, SH//2   # mevcut mouse konumu (yumuşatılmış)
lc = rc = False           # sol/sağ göz kapalı mı?
lt = rt = 0.0             # kapandığı an
drag    = False           # sol drag aktif mi?
tb = tr = 0.0             # son eylem zamanları
msg=""; msg_t=0.0

def say(m): global msg,msg_t; msg=m; msg_t=time.time()
say("Hazır!")
print("EyeOS v6 başladı. Çıkmak için q.")

# ── ANA DÖNGÜ ────────────────────────────────────────────
while True:
    ok, frame = cap.read()
    if not ok: break

    frame = cv2.flip(frame, 1)
    H, W  = frame.shape[:2]
    now   = time.time()

    res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if res.multi_face_landmarks:
        lms = res.multi_face_landmarks[0].landmark

        # ── İRİS → MOUSE ─────────────────────────────────
        if drag:
            # Drag modunda: SADECE SAĞ iris ile hareket
            # Sol göz kapalı, pencereyi sağ gözle yönlendiriyorsun
            ox,oy = get_offset(lms, R_IRIS, R_IN, R_OUT, R_TOP, R_BOT)
        else:
            # Normal modda: iki gözün ortalaması
            lox,loy = get_offset(lms, L_IRIS, L_IN, L_OUT, L_TOP, L_BOT)
            rox,roy = get_offset(lms, R_IRIS, R_IN, R_OUT, R_TOP, R_BOT)
            ox,oy   = (lox+rox)/2, (loy+roy)/2

        # Ölü bölge
        if abs(ox) < DEAD: ox = 0
        if abs(oy) < DEAD: oy = 0

        tx,ty = iris_to_screen(ox, oy, cal)

        # Yumuşatma (drag modunda daha hızlı tepki ver)
        s = SMOOTH * (1.5 if drag else 1.0)
        cx = int(cx + (tx-cx)*s)
        cy = int(cy + (ty-cy)*s)
        pyautogui.moveTo(cx, cy)

        # ── EAR (göz açıklığı) ────────────────────────────
        le = get_ear(lms, L_TOP, L_BOT, L_IN, L_OUT)
        re = get_ear(lms, R_TOP, R_BOT, R_IN, R_OUT)
        lc_now = le < EAR_TH
        rc_now = re < EAR_TH

        # Kapanma başlangıcını kaydet
        if lc_now and not lc: lc=True;  lt=now
        if rc_now and not rc: rc=True;  rt=now

        # Sol göz 2sn kapalı → drag başlat
        if lc and lc_now and not drag and now-lt >= HOLD_T:
            drag=True
            pyautogui.mouseDown(button='left')
            say("◀ DRAG — Sağ gözle yönlendir")

        # Açılma anı
        lo = lc and not lc_now   # sol az önce açıldı
        ro = rc and not rc_now   # sağ az önce açıldı

        if lo or ro:
            ld = now-lt if lo else 0
            rd = now-rt if ro else 0

            if lo and drag:
                # Sol göz açıldı → drag bitti
                drag=False
                pyautogui.mouseUp(button='left')
                say("Drag bitti")

            elif not drag:
                lv = BLINK_MIN < ld < BLINK_MAX if lo else False
                rv = BLINK_MIN < rd < BLINK_MAX if ro else False
                both = lo and ro and abs(lt-rt) < 0.08

                # İki göz kırpma → sol tık
                if both and lv and rv and now-tb > DEBOUNCE:
                    pyautogui.click(button='left')
                    say("◀◀ SOL TIK"); tb=now

                # Sadece sağ göz kırpma → sağ tık
                elif ro and rv and not lc_now and now-tr > DEBOUNCE and now-tb > DEBOUNCE:
                    pyautogui.click(button='right')
                    say("▶ SAĞ TIK"); tr=now

        if not lc_now and lc: lc=False
        if not rc_now and rc: rc=False

        # ── EKRANA BİLGİ ÇİZ ─────────────────────────────
        # İris noktaları
        cv2.circle(frame,(int(lms[L_IRIS].x*W),int(lms[L_IRIS].y*H)),4,(0,255,0),-1)
        cv2.circle(frame,(int(lms[R_IRIS].x*W),int(lms[R_IRIS].y*H)),4,(0,255,0),-1)

        # EAR ve offset
        cl=(0,0,255) if lc_now else (0,255,0)
        cr=(0,0,255) if rc_now else (0,255,0)
        cv2.putText(frame,f"L-EAR:{le:.2f}",( 8,50),cv2.FONT_HERSHEY_SIMPLEX,0.5,cl,1)
        cv2.putText(frame,f"R-EAR:{re:.2f}",(120,50),cv2.FONT_HERSHEY_SIMPLEX,0.5,cr,1)
        cv2.putText(frame,f"ox:{ox:+.2f} oy:{oy:+.2f} | mouse {cx},{cy}",
                    (8,70),cv2.FONT_HERSHEY_SIMPLEX,0.45,(180,180,180),1)

        # Drag dolum çubuğu
        if lc and lc_now and not drag:
            f=min((now-lt)/HOLD_T,1.0)
            cv2.rectangle(frame,(8,80),(8+int(140*f),90),(0,100,255),-1)
            cv2.putText(frame,"Drag hazırlanıyor...",(8,104),
                        cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,100,255),1)

        if drag:
            cv2.rectangle(frame,(0,0),(W,H),(0,80,200),3)  # mavi çerçeve = drag modu
            cv2.putText(frame,"[ DRAG MODU - Sag gozle yon ver ]",
                        (W//2-165,H-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,150,255),2)

    else:
        cv2.putText(frame,"Yüz bulunamadı",(10,50),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)

    # Başlık
    cv2.rectangle(frame,(0,0),(W,28),(25,25,25),-1)
    cv2.putText(frame,"EyeOS v6",(8,20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),1)

    # Durum mesajı
    if now-msg_t < 1.8:
        cv2.rectangle(frame,(0,H-32),(W,H),(20,20,20),-1)
        cv2.putText(frame,msg,(8,H-8),cv2.FONT_HERSHEY_SIMPLEX,0.62,(0,255,200),2)

    cv2.imshow("EyeOS v6", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# Temizlik
if drag: pyautogui.mouseUp(button='left')
cap.release(); cv2.destroyAllWindows(); face_mesh.close()
print("EyeOS v6 kapatıldı.")