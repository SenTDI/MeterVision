import sys
import os
import glob
import cv2
import numpy as np
import pytesseract
import easyocr

_DEFAULT_TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
elif os.path.exists(_DEFAULT_TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = _DEFAULT_TESSERACT_CMD

OUTPUT_DIR = "probe_output"
DIGIT_WHITELIST = "0123456789."


# ---------------------------------------------------------------------------
# 1. Поиск области дисплея
# ---------------------------------------------------------------------------

def find_display_region(img):
    """Грубая эвристика: ищет самый крупный прямоугольный контур с разумным
    соотношением сторон часто дисплей выделяется рамкой/более светлым
    прямоугольником на фоне корпуса. Если не нашли ничего убедительного
    возвращает None, и дальше работаем по всему кадру."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = gray.shape
    best = None
    best_area = 0
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < 0.03 * w_img * h_img:       # слишком маленький не дисплей
            continue
        if area > 0.9 * w_img * h_img:        # почти весь кадр не дисплей
            continue
        aspect = w / h
        if not (1.2 < aspect < 5.0):          # дисплеи обычно шире, чем выше
            continue
        if area > best_area:
            best_area = area
            best = (x, y, w, h)
    return best  # None, если не нашли


# ---------------------------------------------------------------------------
# 2. Варианты бинаризации сравниваем несколько сразу
# ---------------------------------------------------------------------------

def preprocess_variants(gray):
    variants = {}

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants["otsu"] = otsu

    _, otsu_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    variants["otsu_inv"] = otsu_inv
    variants["gray"] = gray
    variants["gray_x3"] = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

    adaptive = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 41, 10,
    )
    variants["adaptive"] = adaptive

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    _, clahe_otsu = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants["clahe_otsu"] = clahe_otsu

    return variants


# ---------------------------------------------------------------------------
# 3. OCR-движки
# ---------------------------------------------------------------------------

def run_tesseract(binary_img):
    results = {}
    for psm in (6, 7, 8, 11, 13):
        config = f"--psm {psm} -c tessedit_char_whitelist={DIGIT_WHITELIST}"
        try:
            text = pytesseract.image_to_string(binary_img, config=config).strip()
        except Exception as e:
            text = f"ERROR: {e}"
        results[f"tesseract_psm{psm}"] = text
    return results


_easyocr_reader = None


def run_easyocr(binary_img):
    global _easyocr_reader
    if _easyocr_reader is None:
        _easyocr_reader = easyocr.Reader(["en"], gpu=False)
    rgb = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2RGB)
    try:
        out = _easyocr_reader.readtext(
            rgb, allowlist=DIGIT_WHITELIST, detail=0,
        )
        text = " ".join(out)
    except Exception as e:
        text = f"ERROR: {e}"
    return {"easyocr": text}


# ---------------------------------------------------------------------------
# 4. Основной прогон по одному файлу
# ---------------------------------------------------------------------------

def process_image(path):
    name = os.path.splitext(os.path.basename(path))[0]
    out_dir = os.path.join(OUTPUT_DIR, name)
    os.makedirs(out_dir, exist_ok=True)

    img = cv2.imread(path)
    if img is None:
        print(f"[{name}] не смог открыть файл")
        return

    cv2.imwrite(os.path.join(out_dir, "00_original.png"), img)

    # region = find_display_region(img)
    region = cv2.selectROI("Выдели дисплей, Enter", img, showCrosshair=False)
    cv2.destroyAllWindows()
    x, y, w, h = region
    if w > 0 and h > 0:
        pad = int(0.03 * max(w, h))
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
        crop = img[y1:y2, x1:x2]
        print(f"[{name}] область выбрана вручную: x={x1}:{x2}, y={y1}:{y2}")
    else:
        crop = img
        print(f"[{name}] область не выбрана беру весь кадр")

    cv2.imwrite(os.path.join(out_dir, "01_display_crop.png"), crop)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    report_rows = []
    variants = preprocess_variants(gray)
    for vname, vimg in variants.items():
        cv2.imwrite(os.path.join(out_dir, f"02_{vname}.png"), vimg)

        tess_results = run_tesseract(vimg)
        for method, text in tess_results.items():
            report_rows.append((vname, method, text))

        eo_result = run_easyocr(vimg)
        for method, text in eo_result.items():
            report_rows.append((vname, method, text))

    print(f"\n=== {name}: результаты ===")
    print(f"{'препроцессинг':<14} {'OCR-метод':<18} результат")
    print("-" * 60)
    for vname, method, text in report_rows:
        shown = text.replace("\n", "\\n") if text else "(пусто)"
        print(f"{vname:<14} {method:<18} {shown}")

    print(f"\nПромежуточные картинки сохранены в: {out_dir}/\n")


def main():
    if len(sys.argv) < 2:
        print("Использование: python meter_ocr_probe.py <фото.jpg | папка/>")
        sys.exit(1)

    target = sys.argv[1]
    if os.path.isdir(target):
        paths = sorted(
            glob.glob(os.path.join(target, "*.jpg"))
            + glob.glob(os.path.join(target, "*.jpeg"))
            + glob.glob(os.path.join(target, "*.png"))
        )
    else:
        paths = [target]

    for p in paths:
        process_image(p)


if __name__ == "__main__":
    main()
