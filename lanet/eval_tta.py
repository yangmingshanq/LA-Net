import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import CachedHAM10000Dataset, build_cached_transform
from engine import predict
from metrics import compute_metrics
from models import build_model

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--flips", default="none,h,v")
    args = ap.parse_args()
    view_names = [v.strip() for v in args.flips.split(",") if v.strip()]

    rd = RES / args.tag
    run = json.loads((rd / f"seed{args.seed}.json").read_text(encoding="utf-8"))
    cfg = run["config"]
    class_names = json.loads((Path(cfg["split_dir"]) / "class_names.json").read_text(encoding="utf-8"))
    model = build_model({**cfg, "pretrained": False, "num_classes": len(class_names)})
    model.load_state_dict(torch.load(rd / f"seed{args.seed}_best.pt", map_location="cpu"))
    device = torch.device("cuda")
    model.to(device).eval()

    data_dir = Path(cfg["data_dir"])
    split_csv = Path(cfg["split_dir"]) / f"split_seed{args.seed}.csv"
    base_tf = build_cached_transform(int(cfg.get("img_size", 224)), False)
    ds = CachedHAM10000Dataset(split_csv, "test", data_dir, base_tf)
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    variants = [(nm, "h" in nm, "v" in nm) for nm in view_names]

    probs_sum, y_ref, ids_ref = None, None, None
    for name, h, v in variants:
        def tf(img, _h=h, _v=v, _base=base_tf):
            t = _base(img)
            if _h:
                t = t.flip(-1)
            if _v:
                t = t.flip(-2)
            return t
        ds.transform = tf
        y, p, ids = predict(model, dl, device, None, True)
        probs_sum = p if probs_sum is None else probs_sum + p
        y_ref, ids_ref = y, ids
    probs = probs_sum / len(variants)
    m = compute_metrics(y_ref, probs, class_names, run["class_counts_train"])
    out = {"tag": args.tag, "seed": args.seed, "flips": args.flips, "variants": [v[0] for v in variants],
           "acc": m["acc"], "bacc": m["bacc"], "macro_f1": m["macro_f1"], "gmean": m["gmean"],
           "few": m["shot_recall"]["few"], "auc": m["auc_macro"]}
    (rd / f"tta_seed{args.seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{args.tag} seed{args.seed} [{args.flips}] acc={m['acc']:.4f} bacc={m['bacc']:.4f} f1={m['macro_f1']:.4f} few={m['shot_recall']['few']:.4f}")


if __name__ == "__main__":
    main()
