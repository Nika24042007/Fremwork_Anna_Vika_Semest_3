
import json
import csv
import math
import os
from collections import Counter, defaultdict
from itertools import combinations
from urllib.parse import urlparse, parse_qs, unquote

from shapely.geometry import Polygon
from shapely.ops import unary_union

INPUT = "labelling_all.json"
CORNER_REL = 0.25
AREA_RATIO_MAX = 2.5
OUT_CSV = "agreement_metrics.csv"
OUT_CONFUSION = "agreement_confusion.json"
ATTRS = ["scale", "viewpoint", "zoom_in", "occlusion"]
LABELS = ["source", "category"] + ATTRS


def image_basename(url):
    p = urlparse(url)
    qs = parse_qs(p.query)
    base = os.path.basename(unquote(qs["d"][0])) if "d" in qs else os.path.basename(unquote(p.path))
    i = base.find("add_data")
    return base[i:] if i > 0 else base


def parse_labels(ann):
    res = ann.get("result", [])
    bbox_ids = {
        r["id"] for r in res
        if r.get("from_name") == "bbox" and r.get("type") == "rectanglelabels"
    }

    parent_of = {}
    for r in res:
        if "id" in r and r.get("parentID"):
            if r["id"] not in parent_of or r.get("type") in ("polygonlabels", "rectanglelabels"):
                parent_of[r["id"]] = r["parentID"]

    def root(rid):
        seen, cur = set(), rid
        while cur and cur not in seen:
            seen.add(cur)
            if cur in bbox_ids:
                return cur
            cur = parent_of.get(cur)
        return None

    source = None
    for r in res:
        if r.get("from_name") == "source" and r.get("type") == "choices":
            ch = r["value"].get("choices", [])
            if ch:
                source = ch[0]

    objs = {}
    for r in res:
        if r.get("from_name") == "bbox" and r.get("type") == "rectanglelabels":
            W, H = r["original_width"], r["original_height"]
            v = r["value"]
            x, y = v["x"] / 100 * W, v["y"] / 100 * H
            w, h = v["width"] / 100 * W, v["height"] / 100 * H
            lab = v.get("rectanglelabels", [])
            objs[r["id"]] = {
                "bbox": [x, y, x + w, y + h],
                "category": lab[0] if lab else None,
                "attrs": {},
                "polygon": None
            }

    for r in res:
        if r.get("type") == "polygonlabels":
            rb = root(r.get("id"))
            if rb not in objs:
                continue

            points = r.get("value", {}).get("points", [])
            if len(points) < 3:
                continue

            W = r.get("original_width")
            H = r.get("original_height")
            if not W or not H:
                continue

            coords = [
                (point[0] / 100 * W, point[1] / 100 * H)
                for point in points
            ]

            polygon = Polygon(coords)
            if not polygon.is_valid:
                polygon = polygon.buffer(0)

            if polygon.is_empty or polygon.area <= 0:
                continue

            if objs[rb]["polygon"] is None:
                objs[rb]["polygon"] = polygon
            else:
                objs[rb]["polygon"] = unary_union([
                    objs[rb]["polygon"],
                    polygon
                ])

    for r in res:
        if r.get("type") == "choices" and r.get("from_name") in ATTRS:
            rb = root(r["id"])
            if rb in objs:
                ch = r["value"].get("choices", [])
                if ch:
                    objs[rb]["attrs"].setdefault(r["from_name"], []).append(ch[0])

    for o in objs.values():
        o["attrs"] = {
            k: Counter(v).most_common(1)[0][0]
            for k, v in o["attrs"].items()
        }

    return {
        "source": source,
        "objects": list(objs.values())
    }


def corners(b):
    return [
        (b[0], b[1]),
        (b[2], b[1]),
        (b[2], b[3]),
        (b[0], b[3])
    ]


def corner_dist(a, b):
    ca, cb = corners(a), corners(b)
    return sum(
        math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        for pa, pb in zip(ca, cb)
    ) / 4


def rect_area(a):
    return max(0, a[2] - a[0]) * max(0, a[3] - a[1])


def match_ok(a, b):
    tol = CORNER_REL * 0.25 * (
        (a[2] - a[0] + a[3] - a[1]) +
        (b[2] - b[0] + b[3] - b[1])
    )

    if corner_dist(a, b) > tol:
        return False

    ra, rb = rect_area(a), rect_area(b)
    if min(ra, rb) <= 0:
        return False

    if max(ra, rb) / min(ra, rb) > AREA_RATIO_MAX:
        return False

    return True


def match_items(A, B):
    used, pairs = set(), []

    for a in A:
        best, bd = None, None

        for j, b in enumerate(B):
            if j in used or not match_ok(a["bbox"], b["bbox"]):
                continue

            d = corner_dist(a["bbox"], b["bbox"])
            if bd is None or d < bd:
                bd, best = d, j

        if best is not None:
            used.add(best)
            pairs.append((a, B[best]))

    return pairs, len(A) - len(pairs), len(B) - len(used)


def polygon_iou(a, b):
    if a is None or b is None:
        return None

    if a.is_empty or b.is_empty:
        return None

    intersection = a.intersection(b).area
    union = a.union(b).area

    if union <= 0:
        return None

    return intersection / union


def agreement_metrics(pairs):
    n = len(pairs)
    if n == 0:
        return None

    po = sum(1 for a, b in pairs if a == b) / n
    ca, cb = Counter(a for a, b in pairs), Counter(b for a, b in pairs)
    labels = sorted(set(ca) | set(cb), key=str)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)

    if abs(1 - pe) < 1e-12:
        kappa = 1.0 if po >= 1 - 1e-12 else 0.0
    else:
        kappa = (po - pe) / (1 - pe)

    conf = Counter((a, b) for a, b in pairs)

    return {
        "n": n,
        "po": po,
        "pe": pe,
        "kappa": kappa,
        "labels": labels,
        "conf": conf
    }


def interpret(k):
    if k is None:
        return "n/a"
    if k < 0:
        return "poor (хуже случайного)"
    if k <= 0.20:
        return "slight"
    if k <= 0.40:
        return "fair"
    if k <= 0.60:
        return "moderate"
    if k <= 0.80:
        return "substantial"
    return "almost perfect"


def main():
    data = json.load(open(INPUT, encoding="utf-8"))
    by_name = defaultdict(list)

    for t in data:
        img = t.get("data", {}).get("image")
        if not img:
            continue

        by_name[image_basename(img)].extend(
            a for a in t.get("annotations", [])
            if not a.get("was_cancelled") and a.get("result")
        )

    buckets = defaultdict(lambda: defaultdict(list))
    pooled = defaultdict(list)
    pooled_iou = []
    pair_images = Counter()
    unmatched = Counter()
    missing_attr = Counter()
    images_used = 0

    for name, anns in sorted(by_name.items()):
        uniq, seen = [], set()

        for a in anns:
            sig = (
                a.get("completed_by"),
                json.dumps(a["result"], sort_keys=True)
            )
            if sig not in seen:
                seen.add(sig)
                uniq.append(a)

        if len(uniq) < 2:
            continue

        images_used += 1
        parsed = [
            (a.get("completed_by"), parse_labels(a))
            for a in uniq
        ]

        for (ia, pa), (ib, pb) in combinations(parsed, 2):
            key = tuple(sorted((ia, ib)))
            pair_images[key] += 1

            if pa["source"] is not None and pb["source"] is not None:
                buckets[key]["source"].append(
                    (pa["source"], pb["source"])
                )
                pooled["source"].append(
                    (pa["source"], pb["source"])
                )

            pairs, ua, ub = match_items(
                pa["objects"],
                pb["objects"]
            )

            unmatched[key] += ua + ub

            for a, b in pairs:
                if a["category"] is not None and b["category"] is not None:
                    buckets[key]["category"].append(
                        (a["category"], b["category"])
                    )
                    pooled["category"].append(
                        (a["category"], b["category"])
                    )

                iou = polygon_iou(a["polygon"], b["polygon"])
                if iou is not None:
                    pooled_iou.append(iou)
                    buckets[key]["polygon_IoU"].append(iou)

                for at in ATTRS:
                    va, vb = a["attrs"].get(at), b["attrs"].get(at)

                    if va is not None and vb is not None:
                        buckets[key][at].append((va, vb))
                        pooled[at].append((va, vb))
                    else:
                        missing_attr[at] += 1

    rows, confusion = [], {}

    def report(title, get):
        print("\n" + "=" * 70)
        print(title)

        for lab in LABELS:
            m = agreement_metrics(get(lab))

            if m is None:
                print(f"  {lab:10s}: нет пар для сравнения")
                continue

            print(
                f"  {lab:10s}: пар={m['n']:4d}  "
                f"PA={m['po'] * 100:6.2f}%  "
                f"p_e={m['pe']:.3f}  "
                f"kappa={m['kappa']:.3f}  "
                f"[{interpret(m['kappa'])}]"
            )

            rows.append([
                title,
                lab,
                m["n"],
                round(m["po"], 4),
                round(m["pe"], 4),
                round(m["kappa"], 4),
                "",
                interpret(m["kappa"])
            ])

            confusion.setdefault(title, {})[lab] = {
                "labels": m["labels"],
                "matrix": [
                    [
                        m["conf"].get((a, b), 0)
                        for b in m["labels"]
                    ]
                    for a in m["labels"]
                ]
            }

    report(
        "ВСЕ ПАРЫ АННОТАТОРОВ (pooled)",
        lambda lab: pooled[lab]
    )

    print("\n" + "=" * 70)
    print("СОГЛАСОВАННОСТЬ ПОЛИГОНОВ (pooled)")

    if pooled_iou:
        mean_iou = sum(pooled_iou) / len(pooled_iou)

        print(
            f"  polygon_IoU: пар={len(pooled_iou):4d}  "
            f"средний IoU={mean_iou:.4f}"
        )

        rows.append([
            "ВСЕ ПАРЫ АННОТАТОРОВ (pooled)",
            "polygon_IoU",
            len(pooled_iou),
            "",
            "",
            "",
            round(mean_iou, 4),
            "mean IoU"
        ])

        confusion.setdefault(
            "ВСЕ ПАРЫ АННОТАТОРОВ (pooled)", {}
        )["polygon_IoU"] = {
            "n": len(pooled_iou),
            "mean_iou": mean_iou,
            "values": pooled_iou
        }
    else:
        print("  polygon_IoU: нет пар полигонов для сравнения")

    print("\n" + "=" * 70)
    print(f"Изображений с >=2 аннотаторами: {images_used}")
    print(
        "Метки, проставленные только одним аннотатором "
        "(не вошли в пары):",
        dict(missing_attr) or "нет"
    )

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "annotators",
            "label",
            "n_pairs",
            "percentage_agreement",
            "expected_agreement",
            "cohens_kappa",
            "mean_iou",
            "interpretation"
        ])
        w.writerows(rows)

    with open(OUT_CONFUSION, "w", encoding="utf-8") as f:
        json.dump(
            confusion,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Сохранено: {OUT_CSV}, {OUT_CONFUSION}")


if __name__ == "__main__":
    main()
