"""Turn the NEU parquet into the folder layout YOLO classification expects. Stratified 80/20 split, fixed seed."""
import io, pathlib, pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
H = pathlib.Path(__file__).parent; out = H / "neu"
df = pd.read_parquet(H / "data_neu_raw" / "train.parquet", columns=["image", "label_str", "filename"])
tr, va = train_test_split(df, test_size=0.2, stratify=df.label_str, random_state=0)
for name, part in (("train", tr), ("val", va)):
    for _, r in part.iterrows():
        d = out / name / r.label_str; d.mkdir(parents=True, exist_ok=True)
        Image.open(io.BytesIO(r.image["bytes"])).convert("RGB").save(d / (pathlib.Path(r.filename).stem + ".png"))
print("train", len(tr), "val", len(va)); print(va.label_str.value_counts().to_dict())
