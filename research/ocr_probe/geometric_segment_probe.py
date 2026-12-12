"""
Геометрическое распознавание 7-сегментных цифр OpenCV.

Запуск:
    python geometric_segment_probe.py samples/sample-water-svey15.png --decimal-after 1 --digits 5
    python geometric_segment_probe.py samples/sample-water-svey15.png --roi 200,372,555,100 --decimal-after 1 --digits 5

  image              путь к фото
  --roi x,y,w,h      область дисплея; если не задана, откроется окно выбора мышью
  --decimal-after N  после какой по счёту цифры ставить точку (0.0960 -> 1)
  --digits N         сколько цифр на дисплее; если не задано, считается
                     автоматически (автокорреляция), но на коротких дисплеях
                     надёжнее задать вручную
  --debug            сохранить промежуточные картинки в debug_geo/
"""

import argparse
import os
import sys

import cv2
import numpy as np

DIGITS_LOOKUP = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
}

TARGET_HEIGHT = 400   # кроп приводится к этой высоте, все пороги ниже от неё зависят
DEBUG_DIR = "debug_geo"


def save_debug(name, img, enabled):
    if enabled:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(DEBUG_DIR, name), img)


# --------------------------------------------------------------------------
# 1. Кроп дисплея
# --------------------------------------------------------------------------

def get_display_crop(img, roi_arg):
    """Возвращает кроп дисплея, приведённый к высоте TARGET_HEIGHT."""
    if roi_arg:
        x, y, w, h = [int(v) for v in roi_arg.split(",")]
    else:
        x, y, w, h = cv2.selectROI("Выдели дисплей, Enter", img,
                                   showCrosshair=False)
        cv2.destroyAllWindows()
    if w <= 0 or h <= 0:
        raise SystemExit("Область не выбрана.")

    crop = img[y:y + h, x:x + w]
    scale = TARGET_HEIGHT / crop.shape[0]
    crop = cv2.resize(crop, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC)
    return crop


# --------------------------------------------------------------------------
# 2. Маска цифр и границы ячеек
# --------------------------------------------------------------------------

def build_mask(gray):
    """Бинарная маска «чернил»: CLAHE (один раз) + медиана + adaptive threshold."""
    eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    med = cv2.medianBlur(eq, 5)
    th = cv2.adaptiveThreshold(med, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 51, 9)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, k)
    return eq, th


def keep_digit_strokes(th):
    """Оставляет только фрагменты, похожие на штрихи цифр: размеры заданы
    долей высоты кропа, а не пикселями, поэтому не зависят от размера фото."""
    H = th.shape[0]
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in cnts]
    W = th.shape[1]
    boxes = [b for b in boxes
             if 0.12 * H <= b[3] <= 0.95 * H       # высота штриха
             and b[2] >= 0.02 * H                  # не тонкая линия
             and b[2] <= 0.6 * b[3]                # вертикальный штрих, не пятно
             and b[0] > 2 and b[1] > 2             # не касается края кропа
             and b[0] + b[2] < W - 2 and b[1] + b[3] < H - 2]
    if not boxes:
        raise SystemExit("Не нашёл штрихов цифр: проверьте область дисплея.")

    # основная высота штриха = самая частая (с точностью до 5 пикселей)
    heights = np.array([b[3] for b in boxes])
    bins = (heights // 5) * 5
    mode_h = np.bincount(bins).argmax() + 2
    main = [b for b in boxes if abs(b[3] - mode_h) <= 0.12 * H]
    if not main:
        main = boxes

    mask = np.zeros_like(th)
    for x, y, w, h in main:
        mask[y:y + h, x:x + w] = 255
    return mask


def split_cells(mask, n_digits=None):
    """Границы ячеек цифр по горизонтали и вертикальный диапазон строки."""
    col = (mask > 0).sum(axis=0).astype(float)
    nz = np.where(col > 0)[0]
    rx1, rx2 = int(nz.min()), int(nz.max()) + 1
    ys = np.where((mask > 0).any(axis=1))[0]
    y1, y2 = int(ys.min()), int(ys.max()) + 1

    width = rx2 - rx1
    if n_digits is None:
        H = mask.shape[0]
        sig = col[rx1:rx2] - col[rx1:rx2].mean()
        ac = np.correlate(sig, sig, mode="full")[len(sig) - 1:]
        lo, hi = int(0.25 * H), min(int(1.2 * H), len(ac) - 1)
        pitch = lo + int(np.argmax(ac[lo:hi]))
        n_digits = max(1, round(width / pitch))

    cell_w = width / n_digits
    cells = [(int(rx1 + i * cell_w), int(rx1 + (i + 1) * cell_w))
             for i in range(n_digits)]
    return cells, (y1, y2)


# --------------------------------------------------------------------------
# 3. Классификация одной цифры
# --------------------------------------------------------------------------

def segment_zones(w, h):
    dW, dH, dHC = int(w * 0.40), int(h * 0.16), int(h * 0.10)
    return {
        "a": ((int(w * 0.12), 0), (int(w * 0.88), dH)),
        "b": ((w - dW, 0), (w, h // 2)),
        "c": ((w - dW, h // 2), (w, h)),
        "d": ((int(w * 0.12), h - dH), (int(w * 0.88), h)),
        "e": ((0, h // 2), (dW, h)),
        "f": ((0, 0), (dW, h // 2)),
        "g": ((int(w * 0.12), h // 2 - dHC), (int(w * 0.88), h // 2 + dHC)),
    }


def classify_digit(eq_cell, ratio=0.35):
    blur = cv2.GaussianBlur(eq_cell, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255,
                          cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # убираем мелкие пятна (десятичная точка, шум), чтобы они не раздвигали
    # границы цифры и не сдвигали зоны сегментов
    n, labels, stats, _ = cv2.connectedComponentsWithStats(th)
    min_area = 0.025 * th.shape[0] * th.shape[1]
    clean = np.zeros_like(th)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
    th = clean

    ys, xs = np.where(th > 0)
    if len(xs) == 0:
        return "?", (0,) * 7
    th = th[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = th.shape

    pattern = []
    for key in "abcdefg":
        (x1, y1), (x2, y2) = segment_zones(w, h)[key]
        cell = th[y1:y2, x1:x2]
        filled = cv2.countNonZero(cell) / cell.size if cell.size else 0
        pattern.append(1 if filled > ratio else 0)
    return DIGITS_LOOKUP.get(tuple(pattern), "?"), tuple(pattern)


# --------------------------------------------------------------------------
# 4. Всё вместе
# --------------------------------------------------------------------------

def recognize(path, roi_arg=None, decimal_after=None, n_digits=None,
              debug=False):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Не могу открыть файл: {path}")

    crop = get_display_crop(img, roi_arg)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    save_debug("01_crop.png", crop, debug)

    eq, th = build_mask(gray)
    save_debug("02_threshold.png", th, debug)

    mask = keep_digit_strokes(th)
    save_debug("03_mask.png", mask, debug)

    cells, (y1, y2) = split_cells(mask, n_digits)
    print(f"строка y=[{y1}:{y2}], цифр: {len(cells)}")

    vis = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
    out = []
    for i, (x1, x2) in enumerate(cells, start=1):
        digit, pattern = classify_digit(eq[y1:y2, x1:x2])
        out.append(digit)
        print(f"  цифра {i} [{x1}:{x2}] сегменты abcdefg={pattern} -> {digit}")
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
        if decimal_after is not None and i == decimal_after:
            out.append(".")
    save_debug("04_cells.png", vis, debug)

    return "".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--roi", help="x,y,w,h")
    p.add_argument("--decimal-after", type=int)
    p.add_argument("--digits", type=int)
    p.add_argument("--debug", action="store_true")
    a = p.parse_args()

    reading = recognize(a.image, a.roi, a.decimal_after, a.digits, a.debug)
    print("\nПоказание:", reading)


if __name__ == "__main__":
    sys.exit(main())
