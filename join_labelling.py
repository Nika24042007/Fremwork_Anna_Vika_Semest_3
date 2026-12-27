# -*- coding: utf-8 -*-
"""
labelling_all.json (Label Studio, 2+ аннотатора) -> итоговая разметка формата DeepFashion2.

Подход:
  - source            : случайно среди аннотаторов изображения;
  - остальная разметка: целиком и без изменений от ОДНОГО случайного аннотатора
                        (рамки, все полигоны вещей, категории, метки);
  - полигон принадлежит вещи по ИЕРАРХИЧЕСКОЙ вложенности (цепочка parentID до рамки,
                        включая полигоны в полигонах);
  - полигон БЕЗ привязки (сирота) не отбрасывается: присваивается вещи по типу и геометрии;
  - если у выбранного аннотатора нет ни одной вещи с полигонами — берётся другой аннотатор;
  - вещи без полигонов в выход не попадают (no_poly_report.txt);
  - низкая согласованность аннотаторов -> только отчёт (low_agreement_report.txt).
"""
import os, re, csv, json, math, random
from collections import Counter, defaultdict
from urllib.parse import urlparse, parse_qs, unquote
import numpy as np
from shapely.geometry import Polygon as ShPoly

INPUT="labelling_all.json"; OUT_DIR="merged_ann"
LOW_AGREE_THR=0.7        # порог IoU объединений масок для отчёта о низкой согласованности
POLY_ASSIGN_MIN=0.5      # доля площади полигона-сироты внутри рамки для пристыковки
NO_POLY_POLICY="drop"    # "drop" — исключать вещи без полигонов; "bbox" — полигон=рамка
SEED=42; NAME_MARKER="add_data"; INT_COORDS=True
PRINT_STATS=True
STATS_FILE="stats.txt"; STATS_CSV="stats.csv"
NO_POLY_REPORT="no_poly_report.txt"; LOW_AGREE_REPORT="low_agreement_report.txt"
ATTRS=["scale","viewpoint","zoom_in","occlusion"]; DEFAULT_ATTR=1
CATEGORIES={"short_sleeve_top":1,"long_sleeve_top":2,"short_sleeve_outwear":3,
 "long_sleeve_outwear":4,"vest":5,"sling":6,"shorts":7,"trousers":8,"skirt":9,
 "short_sleeve_dress":10,"long_sleeve_dress":11,"vest_dress":12,"sling_dress":13}

def image_basename(url):
    p=urlparse(url); qs=parse_qs(p.query)
    base=os.path.basename(unquote(qs["d"][0])) if "d" in qs else os.path.basename(unquote(p.path))
    i=base.find(NAME_MARKER)
    if i>0: return base[i:]
    base=re.sub(r"^[0-9a-f]{8}-","",base); return re.sub(r"_[A-Za-z0-9]{7}(\.\w+)$",r"\1",base)

def vote(c):
    if not c: return None
    m=max(c.values()); return random.choice([k for k,v in c.items() if v==m])
def plural(n,f=("полигон","полигона","полигонов")):
    a,b=abs(n)%10,abs(n)%100
    if 11<=b<=14: return f[2]
    if a==1: return f[0]
    if 2<=a<=4: return f[1]
    return f[2]
def fmt(v): return int(round(v)) if INT_COORDS else round(float(v),2)

def pixel_bbox(v,W,H):
    x,y=v["x"]/100*W, v["y"]/100*H; w,h=v["width"]/100*W, v["height"]/100*H
    rot=v.get("rotation",0) or 0
    if abs(rot)<1e-6: return [x,y,x+w,y+h]
    cx,cy,a=x+w/2,y+h/2,math.radians(rot); xs,ys=[],[]
    for px,py in [(x,y),(x+w,y),(x+w,y+h),(x,y+h)]:
        dx,dy=px-cx,py-cy
        xs.append(cx+dx*math.cos(a)-dy*math.sin(a)); ys.append(cy+dx*math.sin(a)+dy*math.cos(a))
    return [min(xs),min(ys),max(xs),max(ys)]
def pixel_poly(v,W,H): return np.array([[px/100*W,py/100*H] for px,py in v["points"]],float)

def poly_area(pts):
    a=np.asarray(pts,float); x,y=a[:,0],a[:,1]
    return abs(0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y))
def union_geom(polys):
    geoms=[]
    for pts in polys:
        try:
            g=ShPoly(pts).buffer(0)
            if not g.is_empty: geoms.append(g)
        except Exception: pass
    if not geoms: return None
    u=geoms[0]
    for g in geoms[1:]: u=u.union(g)
    return u
def geom_iou(a,b):
    if a is None or b is None: return 0.0
    try:
        u=a.union(b).area
        return a.intersection(b).area/u if u else 0.0
    except Exception: return 0.0
def bbox_geom(o):
    b=o["bbox"]
    return ShPoly([(b[0],b[1]),(b[2],b[1]),(b[2],b[3]),(b[0],b[3])])

# ---------- пристыковка полигона-сироты к вещи по типу и геометрии ----------
def assign_orphan(pg, cat, objs):
    if pg is None or pg.is_empty or pg.area<=0: return None
    cands=[]
    for bid,o in objs.items():
        try: cont=pg.intersection(bbox_geom(o)).area/pg.area
        except Exception: cont=0.0
        cands.append((bid,cont,o["category"]))
    good=[c for c in cands if c[1]>=POLY_ASSIGN_MIN]          # 1) полигон внутри рамки
    if good:
        same=[c for c in good if c[2]==cat]
        return max((same or good),key=lambda c:c[1])[0]
    same_ov=[c for c in cands if c[2]==cat and c[1]>0]        # 2) тот же тип с пересечением
    if same_ov: return max(same_ov,key=lambda c:c[1])[0]
    same=[bid for bid,o in objs.items() if o["category"]==cat]# 3) тот же тип по центру
    if len(same)==1: return same[0]
    if same:
        cx,cy=pg.centroid.x,pg.centroid.y
        def cd(bid):
            b=objs[bid]["bbox"]; return (cx-(b[0]+b[2])/2)**2+(cy-(b[1]+b[3])/2)**2
        return min(same,key=cd)
    ov=[c for c in cands if c[1]>0]                           # 4) любая рамка с пересечением
    if ov: return max(ov,key=lambda c:c[1])[0]
    return None

# ---------- разбор одной аннотации ----------
def parse_annotation(ann):
    res=ann.get("result",[])
    bbox_ids={r["id"] for r in res if r.get("from_name")=="bbox" and r.get("type")=="rectanglelabels"}
    parent_of={}
    for r in res:
        if "id" in r and r.get("parentID"):
            if r["id"] not in parent_of or r.get("type") in ("polygonlabels","rectanglelabels"):
                parent_of[r["id"]]=r["parentID"]
    orphan_map={}   # id полигона-сироты -> рамка, к которой пристыковали
    def root(rid):
        seen,cur=set(),rid
        while cur and cur not in seen:
            seen.add(cur)
            if cur in bbox_ids: return cur
            if cur in orphan_map: return orphan_map[cur]
            cur=parent_of.get(cur)
        return None
    source=None
    for r in res:
        if r.get("from_name")=="source" and r.get("type")=="choices":
            ch=r["value"].get("choices",[])
            if ch: source=ch[0]
    objs={}
    for r in res:
        if r.get("from_name")=="bbox" and r.get("type")=="rectanglelabels":
            W,H=r["original_width"],r["original_height"]; lab=r["value"].get("rectanglelabels",[])
            objs[r["id"]]={"bbox":pixel_bbox(r["value"],W,H),
                "category":lab[0] if lab else None,"attrs":{},"polygons":[]}
    orphans=0
    for r in res:   # полигоны: иерархия, иначе пристыковка по типу+геометрии
        if r.get("from_name")=="segmentation" and r.get("type")=="polygonlabels":
            pts=pixel_poly(r["value"],r["original_width"],r["original_height"])
            if len(pts)<3: continue
            lab=r["value"].get("polygonlabels",[])
            cat=lab[0] if lab else None
            rb=root(r["id"])
            if rb is None:
                try: pg=ShPoly(pts).buffer(0)
                except Exception: pg=None
                rb=assign_orphan(pg,cat,objs)
                if rb is not None:
                    orphan_map[r["id"]]=rb; orphans+=1
            if rb is None: continue
            objs[rb]["polygons"].append({"pts":pts,"cat":cat})
    for r in res:   # метки вещи (после полигонов: учитывает orphan_map)
        if r.get("type")=="choices" and r.get("from_name") in ATTRS:
            rb=root(r["id"])
            if rb in objs:
                ch=r["value"].get("choices",[])
                if ch: objs[rb]["attrs"].setdefault(r["from_name"],[]).append(ch[0])
    for o in objs.values():
        o["attrs"]={k:vote(Counter(v)) for k,v in o["attrs"].items()}
        if o["category"] is None:
            o["category"]=vote(Counter(p["cat"] for p in o["polygons"] if p["cat"]))
    return {"source":source,"objects":list(objs.values()),"orphans":orphans}

def make_item(o):
    cat=o["category"]
    return {"segmentation":[[fmt(v) for v in p["pts"].flatten()] for p in o["polygons"]],
        "scale":o["attrs"].get("scale",DEFAULT_ATTR),"viewpoint":o["attrs"].get("viewpoint",DEFAULT_ATTR),
        "zoom_in":o["attrs"].get("zoom_in",DEFAULT_ATTR),
        "bounding_box":[fmt(v) for v in o["bbox"]],"category_id":CATEGORIES.get(cat,0),
        "occlusion":o["attrs"].get("occlusion",DEFAULT_ATTR),
        "category_name":cat.replace("_"," ") if cat else ""}

def main():
    random.seed(SEED); os.makedirs(OUT_DIR,exist_ok=True)
    data=json.load(open(INPUT,encoding="utf-8"))
    by_name=defaultdict(list)
    for t in data:
        img=t.get("data",{}).get("image")
        if not img: continue
        by_name[image_basename(img)].extend(a for a in t.get("annotations",[])
            if not a.get("was_cancelled") and a.get("result"))
    report,rows=[],[]; ti=tp=0; cats=Counter(); ac={a:Counter() for a in ATTRS}
    ann=Counter(); taken=Counter(); dropped=[]; empty_images=[]; low_agree=[]; bad_out=0
    orph_total=0; switched=0
    for name,anns in sorted(by_name.items()):
        uniq,seen=[],set()
        for a in anns:
            sig=(a.get("completed_by"),json.dumps(a["result"],sort_keys=True))
            if sig not in seen: seen.add(sig); uniq.append(a)
        if not uniq: continue
        parsed=[parse_annotation(a) for a in uniq]
        orph_total+=sum(p["orphans"] for p in parsed)
        ann[len(uniq)]+=1

        # source — случайно; разметка — целиком от одного случайного аннотатора,
        # но если у него нет ни одной вещи с полигонами — берём того, у кого есть
        sources=[p["source"] for p in parsed if p["source"]]
        source=random.choice(sources) if sources else "user"
        pick=random.randrange(len(parsed))
        if not any(o["polygons"] for o in parsed[pick]["objects"]):
            cand=[i for i,p in enumerate(parsed) if any(o["polygons"] for o in p["objects"])]
            if cand:
                pick=random.choice(cand); switched+=1
        chosen=parsed[pick]
        chosen_by=uniq[pick].get("completed_by")
        taken[chosen_by]+=1

        # согласованность (только для отчёта, на данные не влияет)
        geoms=[union_geom([p["pts"] for o in p_["objects"] for p in o["polygons"]]) for p_ in parsed]
        ious=[geom_iou(geoms[i],geoms[j]) for i in range(len(geoms)) for j in range(i+1,len(geoms))]
        counts=[len(p_["objects"]) for p_ in parsed]
        agree=min(ious) if ious else None
        if len(uniq)>=2 and ((agree is not None and agree<LOW_AGREE_THR) or len(set(counts))>1):
            low_agree.append(f"{name}: вещей у аннотаторов={counts}, IoU масок="
                             +", ".join(f"{v:.2f}" for v in ious))

        out={"source":source}; lines=[]; ip=0; items=[]
        for o in chosen["objects"]:
            if not o["polygons"]:
                if NO_POLY_POLICY=="bbox":
                    b=o["bbox"]
                    o=dict(o); o["polygons"]=[{"pts":np.array([[b[0],b[1]],[b[2],b[1]],
                                                [b[2],b[3]],[b[0],b[3]]],float),"cat":o["category"]}]
                else:
                    dropped.append(f"{name}: {o['category'] or 'без типа'} "
                                   f"(bbox={[round(v) for v in o['bbox']]}, аннотатор {chosen_by})")
                    continue
            items.append(o)
        if not items:
            empty_images.append(name); continue
        for i,o in enumerate(items,1):
            it=make_item(o)
            if not it["segmentation"]: bad_out+=1
            out[f"item{i}"]=it; n=len(it["segmentation"]); ip+=n; ti+=1; tp+=n
            cats[it["category_name"]]+=1
            for a in ATTRS: ac[a][it[a]]+=1
            lines.append(f"  {i}. {it['category_name']} - {n} {plural(n)} - scale={it['scale']}, "
                         f"viewpoint={it['viewpoint']}, zoom_in={it['zoom_in']}, occlusion={it['occlusion']}")
            rows.append([name,f"item{i}",it["category_id"],it["category_name"],n,it["scale"],
                         it["viewpoint"],it["zoom_in"],it["occlusion"],len(uniq),source,
                         chosen_by,round(agree,3) if agree is not None else ""])
        block="\n".join([f"{name} [аннотаторов:{len(uniq)}, вещей:{len(items)}, полигонов:{ip}, "
                         f"source={source}, взято у:{chosen_by}, согласованность="
                         f"{f'{agree:.2f}' if agree is not None else '-'}]"]+lines)
        if PRINT_STATS: print(block)
        report.append(block)
        json.dump(out,open(os.path.join(OUT_DIR,os.path.splitext(name)[0]+".json"),"w",encoding="utf-8"),
                  ensure_ascii=False,indent=2)

    summ=["="*64,
        f"Изображений:{len(report)} Вещей:{ti} Полигонов:{tp}",
        f"Аннотаторов на изображение:{dict(sorted(ann.items()))}",
        f"У кого взята разметка (completed_by):{dict(sorted(taken.items()))}",
        f"Пристыковано полигонов-сирот (тип+геометрия):{orph_total}",
        f"Изображений, где выбранного аннотатора заменили (нет полигонов):{switched}",
        "По категориям:",*[f"  {k}:{v}" for k,v in cats.most_common()],
        *[f"{a}:{dict(sorted(ac[a].items()))}" for a in ATTRS],
        f"Исключено вещей без полигонов:{len(dropped)}",
        f"Изображений с низкой согласованностью:{len(low_agree)}",
        f"Изображений без вещей:{len(empty_images)}",
        f"КОНТРОЛЬ: вещей без полигонов в выходе:{bad_out}"]
    print("\n"+"\n".join(summ))
    if STATS_FILE: open(STATS_FILE,"w",encoding="utf-8").write("\n".join(report+[""]+summ))
    if dropped or empty_images:
        open(NO_POLY_REPORT,"w",encoding="utf-8").write(
            "Вещи без полигонов у выбранного аннотатора:\n"+"\n".join(dropped)+
            "\n\nИзображения без вещей:\n"+"\n".join(empty_images)+"\n")
    if low_agree:
        open(LOW_AGREE_REPORT,"w",encoding="utf-8").write(
            "Изображения с низкой согласованностью аннотаторов\n"
            "(разное число вещей или IoU масок ниже порога) — кандидаты на ручную проверку:\n"+
            "\n".join(low_agree)+"\n")
    if STATS_CSV:
        w=csv.writer(open(STATS_CSV,"w",encoding="utf-8",newline=""))
        w.writerow(["image","item","category_id","category_name","n_polygons","scale","viewpoint",
                    "zoom_in","occlusion","n_annotators","source","taken_from","agree_iou"])
        w.writerows(rows)

if __name__=="__main__": main()