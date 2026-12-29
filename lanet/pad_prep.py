import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

DX_MAP = {"BCC": "bcc", "SCC": "akiec", "ACK": "akiec", "NEV": "nv", "SEK": "bkl", "MEL": "mel"}


def _load_one(args):
    path, id_to_rel = args
    im = Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR)
    return args[2] if len(args) > 2 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", default="data/pad_ufes20/parquet")
    ap.add_argument("--out-dir", default="data/pad_ufes20")
    args = ap.parse_args()

    root = Path(args.out_dir)
    ext = root / "extracted"
    img_dir = ext / "images"
    split_dir = root / "splits"
    for d in (img_dir, split_dir, root / "cache"):
        d.mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.parquet_dir).glob("*.parquet"))
    tables = [pq.read_table(f) for f in files]
    table = pa.concat_tables(tables, promote_options="default")
    df = table.to_pandas()
    print("rows:", len(df), "columns:", list(df.columns))

    def get_bytes(v):
        if isinstance(v, dict):
            return v.get("bytes")
        return v

    df["_bytes"] = df["image"].map(get_bytes)
    df = df[df["_bytes"].notna()].reset_index(drop=True)
    print("unique image_id:", df["image_id"].nunique(), "lesion:", df["lesion_id"].nunique(), "patient:", df["patient_id"].nunique())
    print("diagnostic counts:\n", df["diagnostic"].value_counts().to_string())

    df["dx"] = df["diagnostic"].astype(str).str.strip().str.upper().map(DX_MAP)
    unmapped = df[df["dx"].isna()]["diagnostic"].unique().tolist()
    print("unmapped diagnostics:", unmapped)
    df = df[df["dx"].notna()].reset_index(drop=True)
    df["label"] = df["dx"].map({c: i for i, c in enumerate(CLASSES)}).astype(int)

    bad = 0
    for _, r in df.iterrows():
        out = img_dir / f"{r['image_id']}.jpg"
        b = r["_bytes"]
        if not out.exists():
            out.write_bytes(b)
        if not (bytes(b[:3]) == b"\xff\xd8\xff" or bytes(b[:4]) == b"\x89PNG"):
            bad += 1
    print("non image header count:", bad)

    df["relpath"] = "images/" + df["image_id"].astype(str) + ".jpg"
    meta = df.drop(columns=["_bytes", "image"])
    meta.to_csv(ext / "metadata.csv", index=False)
    print("metadata saved:", ext / "metadata.csv")
    print(meta["dx"].value_counts().to_string())

    ids = sorted(meta["image_id"].astype(str).tolist())
    rel = dict(zip(meta["image_id"].astype(str), meta["relpath"]))

    def load_one(iid):
        im = Image.open(ext / rel[iid]).convert("RGB").resize((256, 256), Image.BILINEAR)
        return np.asarray(im, dtype=np.uint8)

    arr = np.lib.format.open_memmap(root / "cache" / "images_256.npy", mode="w+", dtype=np.uint8, shape=(len(ids), 256, 256, 3))
    for k, iid in enumerate(ids):
        arr[k] = load_one(iid)
        if (k + 1) % 500 == 0:
            print("cached", k + 1, "/", len(ids), flush=True)
    arr.flush()
    del arr
    (root / "cache" / "image_index.json").write_text(json.dumps({i: k for k, i in enumerate(ids)}), encoding="utf-8")

    out = meta[["image_id", "lesion_id", "patient_id", "dx", "label", "relpath"]].copy()
    out["split"] = "test"
    out["diagnostic"] = meta["diagnostic"].values
    out.to_csv(split_dir / "split_all_test.csv", index=False)
    (split_dir / "class_names.json").write_text(json.dumps(CLASSES), encoding="utf-8")
    print("done. sizes:", {s: int((out['split'] == s).sum()) for s in out['split'].unique()})


if __name__ == "__main__":
    main()
