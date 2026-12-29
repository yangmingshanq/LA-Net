import argparse
import json
import os
import time
from pathlib import Path


import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import CachedHAM10000Dataset, build_cached_transform
from engine import predict, set_seed
from losses import build_loss
from metrics import compute_metrics
from models import build_model, count_parameters

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            v = yaml.safe_load(v)
        except Exception:
            pass
        cfg[k.strip()] = v
    if args.tag:
        cfg["tag"] = args.tag
    seeds = args.seeds or cfg.get("seeds", [42])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    data_dir = Path(cfg["data_dir"])
    split_dir = Path(cfg["split_dir"])
    out_dir = Path(cfg.get("out_dir", ROOT / "results")) / cfg.get("tag", "kd")
    out_dir.mkdir(parents=True, exist_ok=True)
    class_names = json.loads((split_dir / "class_names.json").read_text(encoding="utf-8"))

    img_size = int(cfg.get("img_size", 224))
    batch_size = int(cfg.get("batch_size", 64))
    epochs = int(cfg.get("epochs", 24))
    patience = int(cfg.get("early_stop_patience", 6))
    kd_w = float(cfg.get("kd_weight", 0.5))
    kd_t = float(cfg.get("kd_temp", 2.0))
    tf_train = build_cached_transform(img_size, True, bool(cfg.get("light_aug", False)))
    tf_eval = build_cached_transform(img_size, False)

    for seed in seeds:
        t0 = time.time()
        set_seed(seed)
        split_csv = split_dir / f"split_seed{seed}.csv"
        df = pd.read_csv(split_csv)
        train_df = df[df["split"] == "train"]
        counts = train_df["label"].value_counts().reindex(range(len(class_names)), fill_value=0).tolist()
        train_ds = CachedHAM10000Dataset(split_csv, "train", data_dir, tf_train)
        val_ds = CachedHAM10000Dataset(split_csv, "val", data_dir, tf_eval)
        test_ds = CachedHAM10000Dataset(split_csv, "test", data_dir, tf_eval)

        labels = train_df["label"].to_numpy()
        cnt = np.bincount(labels, minlength=len(class_names)).astype(np.float64)
        w = 1.0 / cnt[labels]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(labels), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)

        teach = np.load(RES / f"teacher_ens_seed{seed}.npz", allow_pickle=True)
        t_probs = {str(i): p for i, p in zip(teach["train_ids"], teach["train_probs"])}

        model = build_model({**cfg, "num_classes": len(class_names)}).to(device)
        n_params = count_parameters(model)
        criterion, adjust = build_loss(str(cfg.get("loss", "focal")), counts, cfg, device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-4)), weight_decay=float(cfg.get("weight_decay", 5e-4)))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        best = {"val_macro_f1": -1.0, "epoch": -1, "state": None}
        bad = 0
        history = []
        for ep in range(1, epochs + 1):
            t_ep = time.time()
            model.train()
            tl, tn = 0.0, 0
            for x, y, ids in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                pt = torch.tensor(np.stack([t_probs[str(i)] for i in ids]), dtype=torch.float32, device=device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(x)
                    loss = criterion(logits, y)
                    kd = F.kl_div(F.log_softmax(logits.float() / kd_t, dim=1), pt, reduction="batchmean") * (kd_t * kd_t)
                    loss = loss + kd_w * kd
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tl += loss.item() * y.size(0)
                tn += y.size(0)
            scheduler.step()
            y_val, p_val, _ = predict(model, val_loader, device, adjust, True)
            mv = compute_metrics(y_val, p_val, class_names, counts)
            history.append({"epoch": ep, "train_loss": round(tl / max(tn, 1), 4), "val_f1": round(mv["macro_f1"], 4),
                            "val_acc": round(mv["acc"], 4), "sec": round(time.time() - t_ep, 1)})
            print(f"[kd seed {seed}] ep{ep:02d} loss={tl/max(tn,1):.4f} val_acc={mv['acc']:.4f} val_f1={mv['macro_f1']:.4f} ({time.time()-t_ep:.0f}s)", flush=True)
            if mv["macro_f1"] > best["val_macro_f1"] + 1e-5:
                best = {"val_macro_f1": mv["macro_f1"], "epoch": ep, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                bad = 0
            else:
                bad += 1
                if patience and bad >= patience:
                    print(f"[kd seed {seed}] early stop at ep{ep}", flush=True)
                    break

        model.load_state_dict(best["state"])
        y_val, p_val, _ = predict(model, val_loader, device, adjust, True)
        val_metrics = compute_metrics(y_val, p_val, class_names, counts)
        y_test, p_test, test_ids = predict(model, test_loader, device, adjust, True)
        test_metrics = compute_metrics(y_test, p_test, class_names, counts)
        torch.save(best["state"], out_dir / f"seed{seed}_best.pt")
        np.savez(out_dir / f"seed{seed}_test_probs.npz", y_true=y_test, probs=p_test, ids=np.array(test_ids))
        run = {"config": cfg, "seed": seed, "params": int(n_params), "best_epoch": best["epoch"],
               "class_counts_train": counts, "val": val_metrics, "test": test_metrics, "history": history,
               "elapsed_min": round((time.time() - t0) / 60, 2), "kd_weight": kd_w, "kd_temp": kd_t}
        (out_dir / f"seed{seed}.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[kd seed {seed}] DONE test_acc={test_metrics['acc']:.4f} test_f1={test_metrics['macro_f1']:.4f} few={test_metrics['shot_recall']['few']:.4f} ({run['elapsed_min']} min)", flush=True)


if __name__ == "__main__":
    main()
