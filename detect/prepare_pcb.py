"""COCO -> YOLO detection layout. Boxes are pixel [x,y,w,h]; YOLO wants normalised centre/size."""
import json, shutil, pathlib
H = pathlib.Path(__file__).parent; raw = H / "pcb_raw"; out = H / "pcb"
names = None; stats = {}
for split, ann in (("train", "instances_train.json"), ("val", "instances_val.json")):
    d = json.load(open(raw / "annotations" / ann)); names = [c["name"] for c in sorted(d["categories"], key=lambda c: c["id"])]
    ids = {c["id"]: i for i, c in enumerate(sorted(d["categories"], key=lambda c: c["id"]))}
    (out / "images" / split).mkdir(parents=True, exist_ok=True); (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    by = {}
    for a in d["annotations"]: by.setdefault(a["image_id"], []).append(a)
    n = nb = bad = 0
    for im in d["images"]:
        src = raw / split / im["file_name"].split("/")[-1]
        if not src.exists(): bad += 1; continue
        shutil.copy(src, out / "images" / split / src.name); W, Hh = im["width"], im["height"]; lines = []
        for a in by.get(im["id"], []):
            x, y, w, h = a["bbox"]; lines.append(f"{ids[a['category_id']]} {(x + w / 2) / W:.6f} {(y + h / 2) / Hh:.6f} {w / W:.6f} {h / Hh:.6f}")
        (out / "labels" / split / (src.stem + ".txt")).write_text("\n".join(lines)); n += 1; nb += len(lines)
    stats[split] = dict(images=n, boxes=nb, missing_files=bad)
(out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
print(stats, names)
