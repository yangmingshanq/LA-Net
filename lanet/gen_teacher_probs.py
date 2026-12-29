import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import CachedHAM10000Dataset, build_cached_transform
from engine import predict
from models import build_model

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tags", nargs="+", default=["msa_focal", "msa_focal_noms", "msa_focal_noattn"])
    ap.add_argument("--out", default="teacher_ens")
    args = ap.parse_args()
    device = torch.device("cuda")

    tr_probs, te_probs = [], []
    ids_tr, y_tr, ids_te, y_te = None, None, None, None
    for tag in args.tags:
        rd = RES / tag
        run = json.loads((rd / f"seed{args.seed}.json").read_text(encoding="utf-8"))
        cfg = run["config"]
        class_names = json.loads((Path(cfg["split_dir"]) / "class_names.json").read_text(encoding="utf-8"))
        model = build_model({**cfg, "pretrained": False, "num_classes": len(class_names)})
        model.load_state_dict(torch.load(rd / f"seed{args.seed}_best.pt", map_location="cpu"))
        model.to(device).eval()
        tf = build_cached_transform(int(cfg.get("img_size", 224)), False)
        split_csv = Path(cfg["split_dir"]) / f"split_seed{args.seed}.csv"
        data_dir = Path(cfg["data_dir"])
        for split, bucket in (("train", "tr"), ("test", "te")):
            ds = CachedHAM10000Dataset(split_csv, split, data_dir, tf)
            dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
            y, p, ids = predict(model, dl, device, None, True)
            if split == "train":
                if ids_tr is None:
                    ids_tr, y_tr = ids, y
                tr_probs.append(p)
            else:
                if ids_te is None:
                    ids_te, y_te = ids, y
                te_probs.append(p)
        print(f"teacher {tag} seed{args.seed} done", flush=True)
    np.savez(
        RES / f"{args.out}_seed{args.seed}.npz",
        train_probs=np.mean(tr_probs, 0).astype(np.float32), train_y=y_tr, train_ids=np.array(ids_tr),
        test_probs=np.mean(te_probs, 0).astype(np.float32), test_y=y_te, test_ids=np.array(ids_te),
    )
    from sklearn.metrics import f1_score, accuracy_score, recall_score
    pp = np.mean(te_probs, 0)
    print("TEACHER ENS test: acc=%.4f f1=%.4f few=%.4f" % (
        accuracy_score(y_te, pp.argmax(1)), f1_score(y_te, pp.argmax(1), average="macro"),
        np.mean(recall_score(y_te, pp.argmax(1), average=None, labels=[1, 6]))))
    print("saved", RES / f"{args.out}_seed{args.seed}.npz")


if __name__ == "__main__":
    main()
