import argparse
import io
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", default="data/hf_skin_cancer")
    ap.add_argument("--out-dir", default="data/ham10000/extracted")
    args = ap.parse_args()

    pdir = Path(args.parquet_dir)
    files = sorted(pdir.glob("*.parquet"))
    assert files, f"no parquet in {pdir}"
    tables = []
    for f in files:
        t = pq.read_table(f)
        print(f.name, t.num_rows, "rows")
        tables.append(t)
    import pyarrow as pa

    table = pa.concat_tables(tables, promote_options="default")
    df = table.to_pandas()
    print("total rows:", len(df))
    print("columns:", list(df.columns))

    def get_bytes(v):
        if isinstance(v, dict):
            return v.get("bytes")
        return v

    df["_bytes"] = df["image"].map(get_bytes)
    df = df[df["_bytes"].notna()].reset_index(drop=True)
    df = df.drop(columns=["image"])

    print("unique image_id:", df["image_id"].nunique(), "unique lesion_id:", df["lesion_id"].nunique())
    print(df["dx"].value_counts().to_string())

    n_before = len(df)
    df = df.sort_values(["image_id"]).drop_duplicates(subset=["image_id"]).reset_index(drop=True)
    print(f"dedupe by image_id: {n_before} -> {len(df)}")

    bad = 0
    ext = Path(args.out_dir)
    img_dir = ext / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for i, row in df.iterrows():
        b = row["_bytes"]
        out = img_dir / f"{row['image_id']}.jpg"
        if not out.exists():
            out.write_bytes(b)
        if not bytes(b[:3]) == b"\xff\xd8\xff":
            bad += 1
    print("non-jpeg header count:", bad)

    meta = df.drop(columns=["_bytes"]).copy()
    meta.to_csv(ext / "HAM10000_metadata.csv", index=False)
    print("metadata written:", ext / "HAM10000_metadata.csv", len(meta), "rows")
    print(meta["dx"].value_counts().to_string())


if __name__ == "__main__":
    main()
