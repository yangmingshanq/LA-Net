import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader

from dataset import CachedHAM10000Dataset, build_cached_transform
from engine import predict
from models import build_model

SHARED = ["akiec", "bcc", "bkl", "mel", "nv"]


def metrics_block(y_true, y_pred, labels, names):
    recalls = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    return {
        "n": int(len(y_true)),
        "acc": float(accuracy_score(y_true, y_pred)),
        "bacc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "per_class_recall": {names[i]: float(recalls[i]) for i in range(len(labels))},
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data-dir", default="data/pad_ufes20")
    ap.add_argument("--results-dir", default=str(Path(__file__).resolve().parent.parent / "results"))
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    rd = Path(args.results_dir) / args.tag
    run = json.loads((rd / f"seed{args.seed}.json").read_text(encoding="utf-8"))
    cfg = run["config"]
    class_names = json.loads((Path(cfg["split_dir"]) / "class_names.json").read_text(encoding="utf-8"))

    state = torch.load(rd / f"seed{args.seed}_best.pt", map_location="cpu")
    model = build_model({**cfg, "pretrained": False, "num_classes": len(class_names)})
    model.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    data_dir = Path(args.data_dir)
    ds = CachedHAM10000Dataset(data_dir / "splits" / "split_all_test.csv", "test", data_dir,
                               build_cached_transform(int(cfg.get("img_size", 224)), train=False))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    y, probs, ids = predict(model, dl, device, use_amp=True)
    print("evaluated", len(y), "images", probs.shape)

    labels_shared = [class_names.index(c) for c in SHARED]
    probs_masked = probs[:, labels_shared]
    probs_masked = probs_masked / probs_masked.sum(axis=1, keepdims=True)
    pred_mask = np.array(labels_shared)[probs_masked.argmax(axis=1)]

    res = {
        "tag": args.tag, "seed": args.seed,
        "external": "PAD-UFES-20 (2298 clinical images, 6 diagnostics -> 5 shared classes, SCC merged into akiec)",
        "masked5": metrics_block(y, pred_mask, labels_shared, SHARED),
        "unmasked7": {
            **metrics_block(y, probs.argmax(axis=1), list(range(len(class_names))), class_names),
            "note": "natural 7-class argmax (df/vasc never occur in PAD)",
        },
        "pred_distribution_masked": {class_names[c]: int((pred_mask == c).sum()) for c in labels_shared},
    }
    out = Path(args.results_dir) / f"pad_external_{args.tag}_seed{args.seed}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    m = res["masked5"]
    print(f"[{args.tag}] masked5 acc={m['acc']:.4f} bacc={m['bacc']:.4f} macroF1={m['macro_f1']:.4f} recalls={m['per_class_recall']}")
    u = res["unmasked7"]
    print(f"[{args.tag}] unmasked7 acc={u['acc']:.4f} macroF1(7)={u['macro_f1']:.4f}")
    print("saved", out)


if __name__ == "__main__":
    main()
