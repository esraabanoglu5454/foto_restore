import cv2
import numpy as np
import os
# Klasör yoksa oluşturan yardımcı fonksiyon
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
# CLAHE ile lokal kontrast artırma
# Eski fotoğraflarda soluk bölgeleri belirginleştirir
def clahe_contrast(img):
      # BGR -> LAB renk uzayına geçilir
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
      # CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(2.2, (8,8))
    l = clahe.apply(l)
    # LAB -> BGR dönüş
    return cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)
# Renkli görüntüde gürültü azaltma
# Eski taramalardaki film/noise etkisini azaltır
def remove_noise(img):
    return cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)  # renk gürültüsü parlaklık gürültüsü template window search window
# Çizik tespiti
# Black-hat morfolojik işlem ile ince çizgiler bulunur
def detect_scratches(img):
      # Gri tona çevi
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
      # Black-hat için dikdörtgen kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9,9))
    # İnce koyu çizgileri öne çıkarır
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
     # Çizikleri maske haline getirme
    _, mask = cv2.threshold(bh, 18, 255, cv2.THRESH_BINARY)
    # Maske boşluklarını kapatma
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),np.uint8))
    return mask
# Çizikleri inpainting ile doldurma
# TELEA algoritması ile çevreden tahmin eder
def inpaint(img, mask):
    return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)

def sharpen(img):
    blur = cv2.GaussianBlur(img, (0,0), 1.1)
    return cv2.addWeighted(img, 1.6, blur, -0.6, 0)
# Tek bir görüntü için tüm restorasyon adımları
def process_image(image_path):
     # Dosya adını uzantısız al
    name = os.path.splitext(image_path)[0]
    # Her fotoğraf için ayrı klasör
    out = f"output/{name}"
    ensure_dir(out)
# Görüntüyü oku
    img = cv2.imread(image_path)
    if img is None:
        print(f"{image_path} okunamadı!")
        return

    cv2.imwrite(f"{out}/1_orijinal.png", img)
# 2️⃣ Kontrast artırma
    img = clahe_contrast(img)
    cv2.imwrite(f"{out}/2_kontrast.png", img)
# 3️⃣ Gürültü azaltma
    img = remove_noise(img)
    cv2.imwrite(f"{out}/3_gurultu.png", img)
 # 4️⃣ Çizik maskesi oluşturma
    mask = detect_scratches(img)
    cv2.imwrite(f"{out}/4_cizik_maskesi.png", mask)

    img = inpaint(img, mask)
    cv2.imwrite(f"{out}/5_cizik_silindi.png", img)

    img = sharpen(img)
    cv2.imwrite(f"{out}/6_final.png", img)

    print(f"{image_path} BİTTİ")

def main():
    ensure_dir("output")

    photos = [
        "ATATURK.jpeg",
        "Ataturk1930S.jpg.webp",
    ]

    for p in photos:
        process_image(p)

if __name__ == "__main__":
    main()
