import argparse
import json
import os
import time
from pathlib import Path


import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from dataset import (
    CachedHAM10000Dataset,
    HAM10000Dataset,
    build_cached_transform,
    build_transform,
)
from engine import predict, set_seed, train_one_epoch
from losses import build_loss
from metrics import compute_metrics
from models import build_model, count_parameters


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_overrides(cfg, overrides):
    for kv in overrides or []:
        k, v = kv.split("=", 1)
        try:
            val = yaml.safe_load(v)
        except Exception:
            val = v
        cfg[k.strip()] = val
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--set", action="append", default=[], help="override key=value")
    ap.add_argument("--tag", default=None, help="override output tag")
    args = ap.parse_args()

    cfg = apply_overrides(load_cfg(args.config), args.set)
    if args.tag:
        cfg["tag"] = args.tag
    seeds = args.seeds or cfg.get("seeds", [42])
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"[setup] device={device} amp={use_amp} torch={torch.__version__} cuda={torch.version.cuda}")
    if device.type == "cuda":
        print(f"[setup] gpu={torch.cuda.get_device_name(0)} mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    data_dir = Path(cfg["data_dir"])
    split_dir = Path(cfg["split_dir"])
    class_names = json.loads((split_dir / "class_names.json").read_text(encoding="utf-8"))
    out_dir = Path(cfg.get("out_dir", Path(__file__).resolve().parent.parent / "results")) / cfg.get("tag", "exp")
    out_dir.mkdir(parents=True, exist_ok=True)

    img_size = int(cfg.get("img_size", 224))
    batch_size = int(cfg.get("batch_size", 32))
    epochs = int(cfg.get("epochs", 30))
    patience = int(cfg.get("early_stop_patience", 8))
    num_workers = int(cfg.get("num_workers", 0))
    data_mode = str(cfg.get("data_mode", "cache" if (data_dir / "cache" / "images_256.npy").exists() else "raw"))
    print(f"[setup] data_mode={data_mode} img_size={img_size} batch={batch_size} epochs={epochs}")

    if data_mode == "cache":
        ds_cls, tf_train, tf_eval = CachedHAM10000Dataset, build_cached_transform(img_size, True, bool(cfg.get("light_aug", False))), build_cached_transform(img_size, False)
    else:
        ds_cls, tf_train, tf_eval = HAM10000Dataset, build_transform(img_size, True, bool(cfg.get("light_aug", False))), build_transform(img_size, False)

    all_runs = []
    for seed in seeds:
        t0 = time.time()
        set_seed(seed)
        split_csv = split_dir / f"split_seed{seed}.csv"
        df = pd.read_csv(split_csv)
        train_df = df[df["split"] == "train"]
        train_counts = train_df["label"].value_counts().reindex(range(len(class_names)), fill_value=0).tolist()

        train_ds = ds_cls(split_csv, "train", data_dir, tf_train)
        val_ds = ds_cls(split_csv, "val", data_dir, tf_eval)
        test_ds = ds_cls(split_csv, "test", data_dir, tf_eval)

        sampler = None
        if str(cfg.get("sampler", "none")).lower() == "balanced":
            labels = train_df["label"].to_numpy()
            counts = np.bincount(labels, minlength=len(class_names)).astype(np.float64)
            power = float(cfg.get("sampler_power", 1.0))
            w = 1.0 / np.power(counts[labels], power)
            sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(labels), replacement=True)

        g = torch.Generator()
        g.manual_seed(seed)
        loader_kw = dict(num_workers=num_workers, pin_memory=device.type == "cuda")
        if num_workers > 0:
            loader_kw.update(persistent_workers=True, prefetch_factor=2)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
                                  drop_last=False, generator=g, **loader_kw)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, **loader_kw)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, **loader_kw)

        model = build_model({**cfg, "num_classes": len(class_names)}).to(device)
        n_params = count_parameters(model)

        criterion, adjust = build_loss(str(cfg.get("loss", "ce")), train_counts, cfg, device=device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-4)), weight_decay=float(cfg.get("weight_decay", 5e-4)))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best = {"val_macro_f1": -1.0, "epoch": -1, "state": None}
        history = []
        bad_epochs = 0
        for ep in range(1, epochs + 1):
            t_ep = time.time()
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, adjust, use_amp)
            scheduler.step()
            y_val, p_val, _ = predict(model, val_loader, device, adjust, use_amp)
            m_val = compute_metrics(y_val, p_val, class_names, train_counts)
            row = {"epoch": ep, "train_loss": round(train_loss, 5), "val_loss_note": "",
                   "val_acc": round(m_val["acc"], 4), "val_macro_f1": round(m_val["macro_f1"], 4),
                   "val_bacc": round(m_val["bacc"], 4), "val_gmean": round(m_val["gmean"], 4),
                   "val_few": round(m_val["shot_recall"]["few"], 4),
                   "sec": round(time.time() - t_ep, 1)}
            history.append(row)
            print(f"[seed {seed}] ep{ep:02d} loss={train_loss:.4f} val_acc={row['val_acc']:.4f} "
                  f"val_f1={row['val_macro_f1']:.4f} val_few={row['val_few']:.4f} ({row['sec']}s)", flush=True)
            if m_val["macro_f1"] > best["val_macro_f1"] + 1e-5:
                best = {"val_macro_f1": m_val["macro_f1"], "epoch": ep, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if patience and bad_epochs >= patience:
                    print(f"[seed {seed}] early stop at ep{ep} (best ep{best['epoch']} val_f1={best['val_macro_f1']:.4f})", flush=True)
                    break

        model.load_state_dict(best["state"])
        y_val, p_val, _ = predict(model, val_loader, device, adjust, use_amp)
        val_metrics = compute_metrics(y_val, p_val, class_names, train_counts)
        y_test, p_test, test_ids = predict(model, test_loader, device, adjust, use_amp)
        test_metrics = compute_metrics(y_test, p_test, class_names, train_counts)

        torch.save(best["state"], out_dir / f"seed{seed}_best.pt")
        np.savez(out_dir / f"seed{seed}_test_probs.npz", y_true=y_test, probs=p_test, ids=np.array(test_ids))

        run = {
            "config": cfg, "seed": seed, "params": int(n_params), "best_epoch": best["epoch"],
            "class_counts_train": train_counts, "val": val_metrics, "test": test_metrics,
            "history": history, "elapsed_min": round((time.time() - t0) / 60, 2),
        }
        (out_dir / f"seed{seed}.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        all_runs.append(run)
        print(f"[seed {seed}] DONE test_acc={test_metrics['acc']:.4f} test_f1={test_metrics['macro_f1']:.4f} "
              f"test_bacc={test_metrics['bacc']:.4f} test_few={test_metrics['shot_recall']['few']:.4f} "
              f"({run['elapsed_min']} min, best ep{best['epoch']})", flush=True)

    if len(all_runs) > 1:
        agg = {}
        for k in ("acc", "bacc", "macro_f1", "gmean", "auc_macro"):
            vals = [r["test"][k] for r in all_runs]
            agg[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        for g in ("many", "medium", "few"):
            vals = [r["test"]["shot_recall"][g] for r in all_runs]
            agg[f"few_{g}"] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
        (out_dir / "summary.json").write_text(json.dumps(agg, indent=2), encoding="utf-8")
        print("[summary]", json.dumps(agg))


if __name__ == "__main__":
    main()
