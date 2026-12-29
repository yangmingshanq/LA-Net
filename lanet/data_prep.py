import argparse
import json
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

DX_MAP = {
    "melanocytic_nevi": "nv",
    "melanoma": "mel",
    "benign_keratosis-like_lesions": "bkl",
    "basal_cell_carcinoma": "bcc",
    "actinic_keratoses": "akiec",
    "vascular_lesions": "vasc",
    "dermatofibroma": "df",
}


def ensure_extracted(data_dir: Path) -> Path:
    main_zip = data_dir / "ham10000.zip"
    ext = data_dir / "extracted"
    ext.mkdir(parents=True, exist_ok=True)

    def find_meta():
        hits = list(ext.rglob("HAM10000_metadata*.csv"))
        return hits[0] if hits else None

    if find_meta() is None:
        assert main_zip.exists(), f"missing {main_zip}"
        print(f"[extract] {main_zip} -> {ext}")
        with zipfile.ZipFile(main_zip) as zf:
            zf.extractall(ext)

    for zpath in list(ext.rglob("*.zip")):
        if "image" in zpath.name.lower():
            target = ext / "images"
            target.mkdir(exist_ok=True)
            print(f"[extract] nested {zpath.name} -> {target}")
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(target)
    return ext


def build_image_index(ext: Path) -> dict:
    index = {}
    for p in ext.rglob("*"):
        if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            index[p.stem] = p.relative_to(ext).as_posix()
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/ham10000")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    ap.add_argument("--val-folds", type=int, default=1, help="folds reserved for val")
    ap.add_argument("--test-folds", type=int, default=2, help="folds reserved for test")
    ap.add_argument("--n-folds", type=int, default=10)
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    ext = ensure_extracted(data_dir)

    meta_path = next(ext.rglob("HAM10000_metadata*.csv"))
    meta = pd.read_csv(meta_path)
    print("[meta] columns:", list(meta.columns), "rows:", len(meta))

    meta = meta.dropna(subset=["dx", "lesion_id", "image_id"]).copy()
    meta["dx"] = meta["dx"].str.strip().str.lower()
    meta["dx"] = meta["dx"].replace(DX_MAP)
    meta = meta[meta["dx"].isin(CLASSES)]
    meta = meta.drop_duplicates(subset=["image_id"]).reset_index(drop=True)

    index = build_image_index(ext)
    print(f"[index] jpg/png found: {len(index)}")
    meta["relpath"] = meta["image_id"].map(index)
    missing = meta["relpath"].isna().sum()
    print(f"[meta] rows missing image on disk: {missing}")
    meta = meta[meta["relpath"].notna()].reset_index(drop=True)

    meta["label"] = meta["dx"].map({c: i for i, c in enumerate(CLASSES)}).astype(int)

    g = meta.groupby("lesion_id")["dx"].nunique()
    bad = g[g > 1]
    print(f"[check] lesion groups with >1 dx: {len(bad)}")
    if len(bad):
        maj = meta.groupby(["lesion_id", "dx"]).size().reset_index(name="n")
        maj = maj.sort_values("n", ascending=False).drop_duplicates("lesion_id")
        keep = dict(zip(maj["lesion_id"], maj["dx"]))

        mask = meta.apply(lambda r: r["dx"] == keep[r["lesion_id"]], axis=1)
        meta = meta[mask].reset_index(drop=True)

    print("[meta] final images:", len(meta), "lesions:", meta["lesion_id"].nunique())
    print(meta["dx"].value_counts().to_string())

    split_dir = data_dir / "splits"
    split_dir.mkdir(exist_ok=True)
    (split_dir / "class_names.json").write_text(json.dumps(CLASSES, indent=1), encoding="utf-8")

    for seed in args.seeds:
        sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=seed)
        fold = pd.Series(-1, index=meta.index, dtype=int)
        for fi, (_, va_idx) in enumerate(sgkf.split(meta, meta["label"], meta["lesion_id"])):
            fold.iloc[va_idx] = fi
        assert (fold >= 0).all()

        val_folds = set(range(args.val_folds))
        test_folds = set(range(args.val_folds, args.val_folds + args.test_folds))

        def which(f):
            if f in val_folds:
                return "val"
            if f in test_folds:
                return "test"
            return "train"

        split = meta["dx"].copy().to_frame()
        split["image_id"] = meta["image_id"]
        split["lesion_id"] = meta["lesion_id"]
        split["label"] = meta["label"]
        split["relpath"] = meta["relpath"]
        split["split"] = fold.map(which)

        sets = {s: set(split.loc[split["split"] == s, "lesion_id"]) for s in ("train", "val", "test")}
        assert sets["train"].isdisjoint(sets["val"])
        assert sets["train"].isdisjoint(sets["test"])
        assert sets["val"].isdisjoint(sets["test"])

        out = split[["image_id", "lesion_id", "dx", "label", "relpath", "split"]]
        out.to_csv(split_dir / f"split_seed{seed}.csv", index=False)

        tab = out.groupby(["dx", "split"]).size().unstack(fill_value=0).reindex(CLASSES)
        tab["total"] = tab.sum(axis=1)
        tab.to_csv(split_dir / f"stats_seed{seed}.csv")
        print(f"\n===== seed {seed} =====")
        print(tab.to_string())
        sizes = out["split"].value_counts().to_dict()
        print("split sizes:", sizes)
        print("val+test share: %.1f%%" % (100 * (sizes["val"] + sizes["test"]) / len(out)))

    print("\n[done] splits written to", split_dir)


if __name__ == "__main__":
    main()
