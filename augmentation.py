import os
import json
import random
import math
from copy import deepcopy
from typing import List, Tuple, Any
from PIL import Image, ImageEnhance, ImageFilter


def normalize_keys(obj: Any) -> Any:
    """Рекурсивно убирает пробелы в ключах словарей."""
    if isinstance(obj, dict):
        return {k.strip(): normalize_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalize_keys(x) for x in obj]
    return obj


def item_keys(data: dict) -> List[str]:
    """Возвращает все ключи-предметы (item1, item2, item3, ...) в числовом порядке."""
    keys = [k for k in data
            if isinstance(k, str) and k.startswith("item") and isinstance(data[k], dict)]
    def sort_key(k):
        digits = "".join(c for c in k if c.isdigit())
        return (int(digits) if digits else 0, k)
    return sorted(keys, key=sort_key)


def mat_identity() -> List[List[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def mat_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """Композиция a∘b: сначала применяется b, затем a."""
    out = mat_identity()
    for i in range(2):
        for j in range(3):
            out[i][j] = (a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j])
    return out


def mat_apply(m: List[List[float]], x: float, y: float) -> Tuple[float, float]:
    return (m[0][0] * x + m[0][1] * y + m[0][2],
            m[1][0] * x + m[1][1] * y + m[1][2])


def mat_invert(m: List[List[float]]) -> List[List[float]]:
    a, b, c = m[0][0], m[0][1], m[0][2]
    d, e, f = m[1][0], m[1][1], m[1][2]
    det = a * e - b * d
    if det == 0:
        return m
    ia, ib = e / det, -b / det
    id_, ie = -d / det, a / det
    return [[ia, ib, -(ia * c + ib * f)],
            [id_, ie, -(id_ * c + ie * f)],
            [0.0, 0.0, 1.0]]


def mat_flip(W: int) -> List[List[float]]:
    return [[-1.0, 0.0, float(W)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def mat_rotate(W: int, H: int, angle: float) -> List[List[float]]:
    rad = math.radians(angle)
    cos_t, sin_t = math.cos(rad), math.sin(rad)
    cx, cy = W / 2.0, H / 2.0
    return [[cos_t, -sin_t, cx - cos_t * cx + sin_t * cy],
            [sin_t, cos_t, cy - sin_t * cx - cos_t * cy],
            [0.0, 0.0, 1.0]]


def mat_shift(dx: float, dy: float) -> List[List[float]]:
    return [[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]]


def mat_scale(W: int, H: int, scale: float) -> List[List[float]]:
    cx, cy = W / 2.0, H / 2.0
    return [[scale, 0.0, cx - scale * cx], [0.0, scale, cy - scale * cy], [0.0, 0.0, 1.0]]


def clamp_point(x: float, y: float, W: int, H: int) -> Tuple[float, float]:
    return (max(0.0, min(float(W), x)), max(0.0, min(float(H), y)))


def bbox_area(bbox: List[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def compute_scale(bbox: List[float], W: int, H: int) -> int:
    frac = bbox_area(bbox) / float(W * H) * 100.0
    if frac < 10:
        return 1
    if frac < 40:
        return 2
    return 3


def compute_zoom_in(bbox: List[float], W: int, H: int, orig: int) -> int:
    touches = (bbox[0] <= 2.0 or bbox[1] <= 2.0 or
               bbox[2] >= W - 2.0 or bbox[3] >= H - 2.0)
    if not touches:
        return orig
    frac = bbox_area(bbox) / float(W * H)
    if frac < 0.10:
        return max(orig, 3)
    return max(orig, 2)


def is_valid_bbox(bbox: List[float], min_area: float = 50.0) -> bool:
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return False
    return bbox_area(bbox) >= min_area


def transform_item(item: dict, m: List[List[float]], W: int, H: int) -> dict:
    new_item = deepcopy(item)
    new_polys = []
    for flat in new_item.get("segmentation", []):
        pts = []
        for i in range(0, len(flat) - 1, 2):
            nx, ny = mat_apply(m, flat[i], flat[i + 1])
            pts.extend(clamp_point(nx, ny, W, H))
        if len(pts) >= 6:
            new_polys.append(pts)
    if new_polys:
        new_item["segmentation"] = new_polys
        xs = [p for fl in new_polys for p in fl[0::2]]
        ys = [p for fl in new_polys for p in fl[1::2]]
        new_item["bounding_box"] = [min(xs), min(ys), max(xs), max(ys)]
    elif "bounding_box" in new_item:
        bb = new_item["bounding_box"]
        corners = [mat_apply(m, bb[0], bb[1]), mat_apply(m, bb[2], bb[1]),
                   mat_apply(m, bb[0], bb[3]), mat_apply(m, bb[2], bb[3])]
        corners = [clamp_point(x, y, W, H) for x, y in corners]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        new_item["bounding_box"] = [min(xs), min(ys), max(xs), max(ys)]
    if "landmarks" in new_item:
        lm = new_item["landmarks"]
        out = []
        for i in range(0, len(lm) - 2, 3):
            x, y, v = lm[i], lm[i + 1], lm[i + 2]
            if v == 0:
                out.extend([0.0, 0.0, 0.0])
                continue
            nx, ny = mat_apply(m, x, y)
            if 0 <= nx <= W and 0 <= ny <= H:
                out.extend([nx, ny, v])
            else:
                out.extend([0.0, 0.0, 0.0])
        new_item["landmarks"] = out
    if "bounding_box" in new_item:
        bb = new_item["bounding_box"]
        new_item["scale"] = compute_scale(bb, W, H)
        new_item["zoom_in"] = compute_zoom_in(bb, W, H, new_item.get("zoom_in", 1))
    return new_item


def transform_data(data: dict, m: List[List[float]], W: int, H: int) -> dict:
    new_data = deepcopy(data)
    for key in item_keys(new_data):
        new_data[key] = transform_item(new_data[key], m, W, H)
    return new_data


def filter_data(data: dict) -> dict:
    new_data = deepcopy(data)
    for key in item_keys(new_data):
        bbox = new_data[key].get("bounding_box")
        if bbox is None or not is_valid_bbox(bbox):
            del new_data[key]
    return new_data


def build_geometry(W: int, H: int) -> Tuple[List[List[float]], List[str]]:
    """Случайно комбинирует геометрические аугментации в одну аффинную матрицу."""
    m = mat_identity()
    used = []
    if random.random() < 0.5:
        m = mat_mul(mat_flip(W), m)
        used.append("flip")
    if random.random() < 0.5:
        m = mat_mul(mat_rotate(W, H, random.uniform(-15.0, 15.0)), m)
        used.append("rotate")
    if random.random() < 0.5:
        m = mat_mul(mat_shift(random.uniform(-W * 0.1, W * 0.1),
                              random.uniform(-H * 0.1, H * 0.1)), m)
        used.append("shift")
    if random.random() < 0.4:
        m = mat_mul(mat_scale(W, H, random.uniform(0.8, 1.2)), m)
        used.append("scale")
    return m, used


def apply_photometric(img: Image.Image) -> Tuple[Image.Image, List[str]]:
    """Случайно комбинирует фотометрические аугментации."""
    used = []
    if random.random() < 0.6:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.7, 1.3))
        used.append("brightness")
    if random.random() < 0.6:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3))
        used.append("contrast")
    if random.random() < 0.5:
        img = ImageEnhance.Color(img).enhance(random.uniform(0.7, 1.3))
        used.append("saturation")
    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0)))
        used.append("blur")
    return img, used


def apply_geom_to_image(img: Image.Image, m: List[List[float]]) -> Image.Image:
    inv = mat_invert(m)
    return img.transform(img.size, Image.AFFINE,
                         (inv[0][0], inv[0][1], inv[0][2],
                          inv[1][0], inv[1][1], inv[1][2]),
                         resample=Image.BICUBIC, fillcolor=(0, 0, 0))


def augment_image_and_annotation(img_path: str, data: dict) -> Tuple[Image.Image, dict, str]:
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    m, geom_used = build_geometry(W, H)
    new_img = apply_geom_to_image(img, m)
    new_img, photo_used = apply_photometric(new_img)
    new_data = transform_data(data, m, W, H)
    return new_img, new_data, "+".join(geom_used + photo_used) or "none"


def process_dataset(images_dir: str, jsons_dir: str, output_images_dir: str,
                    output_jsons_dir: str, n_augment: int) -> None:
    valid_files = []
    for filename in os.listdir(images_dir):
        if filename.lower().endswith(".jpg"):
            base = os.path.splitext(filename)[0]
            if os.path.exists(os.path.join(jsons_dir, f"{base}.json")):
                valid_files.append((filename, f"{base}.json"))

    max_id = 0
    for fname, _ in valid_files:
        try:
            fid = int(os.path.splitext(fname)[0])
            if fid > max_id:
                max_id = fid
        except ValueError:
            pass

    selected = random.sample(valid_files, min(n_augment, len(valid_files)))

    os.makedirs(output_images_dir, exist_ok=True)
    os.makedirs(output_jsons_dir, exist_ok=True)

    aug_counter = 0
    skipped_no_bbox = 0
    skipped_parse_error = 0

    for img_filename, json_filename in selected:
        img_path = os.path.join(images_dir, img_filename)
        json_path = os.path.join(jsons_dir, json_filename)
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = normalize_keys(json.load(f))
        except Exception:
            skipped_parse_error += 1
            continue

        try:
            new_img, new_data, aug_desc = augment_image_and_annotation(img_path, data)
            new_data = filter_data(new_data)

            if not item_keys(new_data):
                skipped_no_bbox += 1
                continue

            new_id = max_id + aug_counter + 1
            new_img_name = f"{new_id:06d}.jpg"
            new_json_name = f"{new_id:06d}.json"

            new_img.save(os.path.join(output_images_dir, new_img_name), quality=95)
            with open(os.path.join(output_jsons_dir, new_json_name), "w", encoding="utf-8") as f:
                json.dump(new_data, f, ensure_ascii=False, indent=2)

            aug_counter += 1
        except Exception:
            skipped_parse_error += 1
            continue

    print(f"[RESULT] Успешно аугментировано: {aug_counter}")
    print(f"[RESULT] Пропущено (нет bbox после аугментации): {skipped_no_bbox}")
    print(f"[RESULT] Пропущено (ошибка парсинга): {skipped_parse_error}")


if __name__ == "__main__":
    process_dataset("images", "jsons", "augmented_images", "augmented_jsons", 750)