# -*- coding: utf-8 -*-
"""
Визуализация итоговой разметки (json из merged_ann):
  bbox        — контур (без заливки)
  полигон     — полупрозрачная заливка + тонкий контур
  цвет        — по типу вещи (category_id)

Зависимости: pip install pillow
"""

import os
import json
import hashlib
from collections import Counter
from PIL import Image, ImageDraw, ImageFont

# ============================== НАСТРОЙКИ ==============================
ANN_DIR = "merged_ann"      # где лежат итоговые json
IMG_DIR = "clothes_data"    # где лежат исходные изображения
OUT_DIR = "vis"             # куда сохранять визуализации

ALPHA             = 90      # прозрачность заливки полигона: 0..255 (меньше = прозрачнее)
DRAW_POLY_OUTLINE = True    # тонкий контур полигона поверх заливки
DRAW_LABELS       = True    # подпись у каждого bbox
DRAW_ATTRS        = True    # в подписи показывать scale/viewpoint/zoom_in/occlusion
DRAW_HEADER       = True    # служебная строка сверху (имя, source, число вещей)
DRAW_LEGEND       = False   # легенда цветов в левом нижнем углу
OUT_EXT           = ".jpg"  # формат сохранения (".jpg" или ".png")
LIMIT             = 0       # 0 = все файлы, иначе первые N
ONLY_STEMS        = []      # например ["add_data_1", "add_data_093"]; пусто = все

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# цвет на каждую категорию (DeepFashion2 category_id)
PALETTE = {
    1:  (230, 25, 75),    # short sleeve top
    2:  (60, 180, 75),    # long sleeve top
    3:  (255, 200, 0),    # short sleeve outwear
    4:  (0, 130, 200),    # long sleeve outwear
    5:  (245, 130, 48),   # vest
    6:  (145, 30, 180),   # sling
    7:  (70, 220, 240),   # shorts
    8:  (240, 50, 230),   # trousers
    9:  (170, 245, 60),   # skirt
    10: (250, 150, 190),  # short sleeve dress
    11: (0, 128, 128),    # long sleeve dress
    12: (150, 110, 255),  # vest dress
    13: (170, 110, 40),   # sling dress
}
# =======================================================================


def load_font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf",
                 "C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def cat_color(item):
    cid = item.get("category_id")
    if cid in PALETTE:
        return PALETTE[cid]
    name = (item.get("category_name") or "unknown").encode("utf-8")
    h = int(hashlib.md5(name).hexdigest(), 16)
    return (80 + (h >> 16 & 175), 80 + (h >> 8 & 175), 80 + (h & 175))


def text_color(bg):
    r, g, b = bg
    return (0, 0, 0) if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (255, 255, 255)


def strip_keys(d):
    return {(k.strip() if isinstance(k, str) else k): v for k, v in d.items()}


def read_items(ann):
    ann = strip_keys(ann)
    items = []
    for k in sorted(ann.keys(), key=lambda s: (len(s), s)):
        if isinstance(k, str) and k.startswith("item") and isinstance(ann[k], dict):
            items.append(strip_keys(ann[k]))
    return ann.get("source", "?"), items


def poly_points(flat, W, H):
    pts = [(max(0, min(W - 1, float(flat[i]))),
            max(0, min(H - 1, float(flat[i + 1]))))
           for i in range(0, len(flat) - 1, 2)]
    return pts if len(pts) >= 3 else None


def label_text(idx, item, n_poly):
    name = item.get("category_name") or f"cat {item.get('category_id')}"
    s = f"{idx}. {name} ({n_poly})"
    if DRAW_ATTRS:
        s += (f"  s{item.get('scale', '?')} v{item.get('viewpoint', '?')}"
              f" z{item.get('zoom_in', '?')} o{item.get('occlusion', '?')}")
    return s


def draw_label(d, xy, text, color, font, W, H):
    x, y = xy
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    tw, th = r - l, b - t
    pad = 3
    bx = max(0, min(W - tw - 2 * pad, x))
    by = y - th - 2 * pad
    if by < 0:
        by = min(H - th - 2 * pad, y + 1)
    d.rectangle([bx, by, bx + tw + 2 * pad, by + th + 2 * pad], fill=color)
    d.text((bx + pad, by + pad - t), text, fill=text_color(color), font=font)


def visualize(img_path, ann_path, out_path):
    with open(ann_path, encoding="utf-8") as f:
        ann = json.load(f)
    source, items = read_items(ann)

    base = Image.open(img_path).convert("RGBA")
    W, H = base.size

    bbox_w = max(2, round(min(W, H) / 250))
    poly_w = max(1, bbox_w - 1)
    font = load_font(max(12, round(min(W, H) * 0.022)))

    # 1) полупрозрачная заливка полигонов — на отдельном слое
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    shapes = []
    for idx, it in enumerate(items, 1):
        color = cat_color(it)
        polys = []
        for flat in it.get("segmentation", []):
            pts = poly_points(flat, W, H)
            if pts:
                od.polygon(pts, fill=color + (ALPHA,))
                polys.append(pts)
        shapes.append((idx, it, color, polys))
    img = Image.alpha_composite(base, overlay)

    # 2) контуры полигонов, рамки и подписи — поверх, непрозрачно
    d = ImageDraw.Draw(img)
    for idx, it, color, polys in shapes:
        if DRAW_POLY_OUTLINE:
            for pts in polys:
                d.line(pts + [pts[0]], fill=color, width=poly_w, joint="curve")
        bb = it.get("bounding_box")
        if bb and len(bb) == 4:
            x1 = max(0, min(W - 1, bb[0])); y1 = max(0, min(H - 1, bb[1]))
            x2 = max(0, min(W - 1, bb[2])); y2 = max(0, min(H - 1, bb[3]))
            if x2 > x1 and y2 > y1:
                d.rectangle([x1, y1, x2, y2], outline=color, width=bbox_w)
                if DRAW_LABELS:
                    draw_label(d, (x1, y1), label_text(idx, it, len(polys)), color, font, W, H)

    if DRAW_HEADER:
        head = f"{os.path.basename(img_path)} | source={source} | items={len(items)}"
        draw_label(d, (0, 0), head, (30, 30, 30), font, W, H)

    if DRAW_LEGEND and shapes:
        seen, rows = set(), []
        for _, it, color, _ in shapes:
            name = it.get("category_name") or str(it.get("category_id"))
            if name not in seen:
                seen.add(name); rows.append((name, color))
        l, t, r, b = d.textbbox((0, 0), "Ag", font=font)
        th = b - t + 6
        box_h = th * len(rows) + 6
        y0 = H - box_h
        d.rectangle([0, y0, 260, H], fill=(255, 255, 255))
        for i, (name, color) in enumerate(rows):
            yy = y0 + 3 + i * th
            d.rectangle([6, yy + 2, 22, yy + th - 4], fill=color)
            d.text((28, yy), name, fill=(0, 0, 0), font=font)

    img.convert("RGB").save(out_path, quality=95)
    return len(items), sum(len(p) for _, _, _, p in shapes), [it.get("category_name") for it in items]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # индекс изображений: имя без расширения -> путь
    images = {}
    for f in os.listdir(IMG_DIR):
        stem, ext = os.path.splitext(f)
        if ext.lower() in IMAGE_EXTS:
            images[stem] = os.path.join(IMG_DIR, f)

    ann_files = sorted(f for f in os.listdir(ANN_DIR) if f.lower().endswith(".json"))
    if ONLY_STEMS:
        ann_files = [f for f in ann_files if os.path.splitext(f)[0] in ONLY_STEMS]
    if LIMIT:
        ann_files = ann_files[:LIMIT]

    done = missing = 0
    total_items = total_polys = 0
    cats = Counter()
    for fn in ann_files:
        stem = os.path.splitext(fn)[0]
        if os.path.splitext(stem)[1].lower() in IMAGE_EXTS:   # add_data_1.webp.json
            stem = os.path.splitext(stem)[0]
        img_path = images.get(stem)
        if img_path is None:
            print(f"!! нет изображения для {fn}")
            missing += 1
            continue
        out_path = os.path.join(OUT_DIR, stem + OUT_EXT)
        n_items, n_polys, names = visualize(img_path, os.path.join(ANN_DIR, fn), out_path)
        total_items += n_items
        total_polys += n_polys
        cats.update(n for n in names if n)
        done += 1
        print(f"{stem}: вещей {n_items}, полигонов {n_polys}")

    print("=" * 60)
    print(f"Готово: {done} файлов в '{OUT_DIR}', без изображений: {missing}")
    print(f"Вещей: {total_items}, полигонов: {total_polys}")
    for k, v in cats.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()