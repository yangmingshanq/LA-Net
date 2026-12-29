import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "tables"
OUT.mkdir(exist_ok=True)


def agg_tag(tag):
    rows = []
    for f in sorted(RES.glob(f"{tag}/seed*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        t = r["test"]
        rows.append({
            "seed": r["seed"], "params_M": r["params"] / 1e6, "acc": t["acc"], "bacc": t["bacc"],
            "macro_f1": t["macro_f1"], "gmean": t["gmean"], "auc": t["auc_macro"],
            "many": t["shot_recall"]["many"], "medium": t["shot_recall"]["medium"], "few": t["shot_recall"]["few"],
            "best_ep": r["best_epoch"], "min": r["elapsed_min"],
        })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    out = {"n": len(df), "params_M": df["params_M"].iloc[0], "min": df["min"].mean()}
    for k in ("acc", "bacc", "macro_f1", "gmean", "auc", "many", "medium", "few"):
        out[k] = df[k].mean()
        out[k + "_std"] = df[k].std(ddof=1) if len(df) > 1 else np.nan
    return out


def fmt(a, s, n):
    if n > 1 and not np.isnan(s):
        return f"{a:.4f}±{s:.4f}"
    return f"{a:.4f}"


def main():
    md = []

    rows_ce = [
        ("MobileNetV3-Small", "base_mobilenetv3_small_ce"),
        ("MobileNetV3-Large", "base_mobilenetv3_ce"),
        ("EfficientNet-B0", "base_efficientnet_b0_ce"),
        ("DenseNet121", "base_densenet121_ce"),
        ("ResNet50", "base_resnet50_ce"),
        ("MSA-Net", "msa_arch_ce"),
    ]
    rows_lt = [
        ("MobileNetV3-Large + Focal/BS", "base_mobilenetv3_focal"),
        ("EfficientNet-B0 + Focal/BS", "base_efficientnet_b0_focal"),
        ("DenseNet121 + Focal/BS", "base_densenet121_focal"),
        ("ResNet50 + Focal/BS", "resnet50_focal"),
        ("MSA-Net (full, MS-FEM + CBAM)", "msa_focal"),
        ("MSA-Net w/o MS-FEM", "msa_focal_noms"),
        ("MSA-Net w/o attn", "msa_focal_noattn"),
        ("LA-Net w/o attn", "la_net_noattn"),
        ("LA-Net + KD (T=2.0)", "kd_noms"),
        ("LA-Net + KD (T=1.0, ours)", "kd_best"),
        ("LA-Net + KD (T=1.0) @256px (ours)", "kd_best256"),
        ("LA-Net + KD (T=0.5)", "kd_temp05"),
        ("LA-Net @256px", "noms_res256"),
        ("LA-Net cosine head", "noms_cos"),
    ]

    def table_block(title, rows, fname):
        lines = [f"### {title}", "", "| Method | #seeds | Params (M) | Acc | bAcc | macro-F1 | G-mean | few-shot |", "|---|---|---|---|---|---|---|---|"]
        csv_rows = []
        for name, tag in rows:
            a = agg_tag(tag)
            if a is None:
                lines.append(f"| {name} | - | - | - | - | - | - | - |")
                continue
            lines.append(f"| {name} | {a['n']} | {a['params_M']:.2f} | {fmt(a['acc'], a['acc_std'], a['n'])} | {fmt(a['bacc'], a['bacc_std'], a['n'])} | {fmt(a['macro_f1'], a['macro_f1_std'], a['n'])} | {fmt(a['gmean'], a['gmean_std'], a['n'])} | {fmt(a['few'], a['few_std'], a['n'])} |")
            csv_rows.append({"method": name, "tag": tag, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()}})
        lines.append("")
        (OUT / fname).write_text("\n".join(lines), encoding="utf-8")
        return "\n".join(lines), csv_rows

    t1, c1 = table_block("Table 1  HAM10000 main results with CE loss (no long-tail recipe)", rows_ce, "table1_ce.md")
    t2, c2 = table_block("Table 2  HAM10000 main results with Focal + balanced sampling (BS)", rows_lt, "table2_focal.md")
    pd.DataFrame(c1 + c2).to_csv(OUT / "main_results.csv", index=False)

    abl = [
        ("Architecture / recipe ablation (Focal+BS unless noted)", [
            ("MSA-Net full (MS-FEM + CBAM)", "msa_focal"),
            ("- w/o MS-FEM  (= LA-Net, 3.10M)", "msa_focal_noms"),
            ("- w/o attention", "msa_focal_noattn"),
            ("- LA-Net w/o attention (final-model ablation)", "la_net_noattn"),
            ("- LA-Net + teacher-ensemble KD", "kd_noms"),
            ("- LA-Net + KD (T=1.0, ours)", "kd_best"),
            ("- LA-Net + KD (T=1.0) @256px", "kd_best256"),
            ("- LA-Net + KD (T=0.5)", "kd_temp05"),
            ("- LA-Net @256px", "noms_res256"),
            ("- LA-Net cosine head", "noms_cos"),
            ("- +stride-8 branch (MS-FEM v2)", "msa_v2_focal"),
            ("- CE loss, no sampling", "msa_arch_ce"),
        ]),
        ("Attention type", [
            ("CBAM (full)", "msa_focal"),
            ("ECA", "msa_focal_eca"),
            ("SE", "msa_focal_se"),
            ("none", "msa_focal_noattn"),
        ]),
        ("Loss / sampling recipe (seed 42)", [
            ("CE", "msa_arch_ce"),
            ("Focal + balanced sampler (alpha=1)", "msa_focal"),
            ("Focal + sampler alpha=0.5", "msa_focal_pow05"),
            ("Focal, no sampler", "msa_focal_nosamp"),
            ("Focal + class-balanced weights (Focal-CB) + sampler", "msa_full"),
            ("CB weights + sampler", "msa_cb"),
            ("Focal-CB, no sampler", "msa_nosampler"),
            ("Logit adjustment + sampler", "msa_la"),
        ]),
    ]
    lines = ["### Table 3  Ablations on HAM10000 (test)", "", "| Group | Setting | #seeds | Acc | bAcc | macro-F1 | few-shot |", "|---|---|---|---|---|---|---|"]
    abl_csv = []
    for gname, rows in abl:
        for name, tag in rows:
            a = agg_tag(tag)
            if a is None:
                continue
            lines.append(f"| {gname} | {name} | {a['n']} | {fmt(a['acc'], a['acc_std'], a['n'])} | {fmt(a['bacc'], a['bacc_std'], a['n'])} | {fmt(a['macro_f1'], a['macro_f1_std'], a['n'])} | {fmt(a['few'], a['few_std'], a['n'])} |")
            abl_csv.append({"group": gname, "setting": name, "tag": tag, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in a.items()}})
    lines.append("")
    (OUT / "table3_ablation.md").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(abl_csv).to_csv(OUT / "ablation.csv", index=False)

    ext_rows = [("MobileNetV3-Large + Focal/BS", "base_mobilenetv3_focal"), ("EfficientNet-B0 + Focal/BS", "base_efficientnet_b0_focal"),
                ("DenseNet121 + Focal/BS", "base_densenet121_focal"), ("MSA-Net (full)", "msa_focal"),
                ("LA-Net (3.10M) = MSA-Net w/o MS-FEM", "msa_focal_noms"), ("LA-Net w/o attn", "la_net_noattn"),
                ("LA-Net + KD (T=2.0)", "kd_noms"), ("LA-Net + KD (T=1.0, ours)", "kd_best"),
                ("LA-Net + KD (T=1.0) @256px", "kd_best256"), ("LA-Net + KD (T=0.5)", "kd_temp05"),
                ("LA-Net @256px", "noms_res256"), ("LA-Net cosine", "noms_cos"),
                ("MSA-Net w/o attn", "msa_focal_noattn")]
    lines = ["### Table 4  External validation on PAD-UFES-20 (masked-5, 2298 images)", "", "| Method | #seeds | Acc | bAcc | macro-F1 |", "|---|---|---|---|---|"]
    ext_csv = []
    for name, tag in ext_rows:
        rs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in sorted(glob.glob(str(RES / f"pad_external_{tag}_seed*.json")))]
        if not rs:
            continue
        m = np.array([[r["masked5"]["acc"], r["masked5"]["bacc"], r["masked5"]["macro_f1"]] for r in rs])
        n = len(rs)
        sd = m.std(0, ddof=1) if n > 1 else np.zeros(3)
        lines.append(f"| {name} | {n} | {fmt(m[:,0].mean(), sd[0], n)} | {fmt(m[:,1].mean(), sd[1], n)} | {fmt(m[:,2].mean(), sd[2], n)} |")
        ext_csv.append({"method": name, "tag": tag, "n": n, "acc": round(m[:,0].mean(),4), "acc_std": round(float(sd[0]),4),
                        "bacc": round(m[:,1].mean(),4), "bacc_std": round(float(sd[1]),4), "macro_f1": round(m[:,2].mean(),4), "macro_f1_std": round(float(sd[2]),4)})
    lines.append("")
    (OUT / "table4_external.md").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(ext_csv).to_csv(OUT / "external.csv", index=False)

    eff = [("MSA-Net (full, MS-FEM+CBAM)", 3.84, 0.36), ("MSA-Net w/o MS-FEM", 3.10, 0.22), ("MSA-Net w/o attn", 3.83, 0.36),
           ("MobileNetV3-Large", 4.21, 0.22), ("EfficientNet-B0", 4.02, 0.38), ("DenseNet121", 6.96, 2.83), ("ResNet50", 23.52, 4.13)]
    lines = ["### Table 5  Model efficiency (single 224x224 input, thop count)", "", "| Model | Params (M) | FLOPs (G) |", "|---|---|---|"]
    for n, p, f in eff:
        lines.append(f"| {n} | {p:.2f} | {f:.2f} |")
    lines.append("")
    (OUT / "table5_efficiency.md").write_text("\n".join(lines), encoding="utf-8")

    tta_lines = ["### Table 6  Inference-time 3-view flip TTA on HAM10000 test (mean over available seeds)", "",
                 "| Model | #seeds | Acc (no TTA -> TTA) | bAcc (no TTA -> TTA) | macro-F1 (no TTA -> TTA) |", "|---|---|---|---|---|"]
    for name, tag in [("MSA-Net full", "msa_focal"), ("LA-Net (3.10M)", "msa_focal_noms"),
                      ("MSA-Net w/o attn", "msa_focal_noattn"),                       ("LA-Net + KD (T=2.0)", "kd_noms"),
                      ("LA-Net + KD (T=1.0, ours)", "kd_best"), ("LA-Net + KD (T=1.0) @256px", "kd_best256"),
                      ("LA-Net + KD (T=0.5)", "kd_temp05"), ("LA-Net @256px", "noms_res256"),
                      ("LA-Net cosine head", "noms_cos")]:
        no = [json.loads(f.read_text(encoding="utf-8"))["test"] for f in sorted(RES.glob(f"{tag}/seed*.json"))]
        tt = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(RES.glob(f"{tag}/tta_seed*.json"))]
        if not no or not tt:
            continue
        a0 = np.mean([[r["acc"], r["bacc"], r["macro_f1"]] for r in no], 0)
        a1 = np.mean([[r["acc"], r["bacc"], r["macro_f1"]] for r in tt], 0)
        tta_lines.append(f"| {name} | {len(tt)} | {a0[0]:.4f} -> {a1[0]:.4f} | {a0[1]:.4f} -> {a1[1]:.4f} | {a0[2]:.4f} -> {a1[2]:.4f} |")
    tta_lines.append("")
    (OUT / "table6_tta.md").write_text("\n".join(tta_lines), encoding="utf-8")

    stats = pd.read_csv(r"D:\msa_net_data\data\ham10000\splits\stats_seed42.csv", index_col=0)
    cols = list(stats.columns)
    stat_lines = ["### Table 0  HAM10000 split (seed 42, grouped by lesion_id)", "", "| Class | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for idx, row in stats.iterrows():
        stat_lines.append(f"| {idx} | " + " | ".join(f"{v:.0f}" if float(v).is_integer() else f"{v}" for v in row.values) + " |")
    stat_lines.append("")
    lines = stat_lines
    (OUT / "table0_dataset.md").write_text("\n".join(lines), encoding="utf-8")

    full_md = "\n".join([t1, t2,
                         (OUT / "table3_ablation.md").read_text(encoding="utf-8"),
                         (OUT / "table4_external.md").read_text(encoding="utf-8"),
                         (OUT / "table5_efficiency.md").read_text(encoding="utf-8"),
                         (OUT / "table6_tta.md").read_text(encoding="utf-8"),
                         (OUT / "table0_dataset.md").read_text(encoding="utf-8")])
    (OUT / "all_tables.md").write_text(full_md, encoding="utf-8")
    print("written to", OUT)
    print(full_md[:1200])


if __name__ == "__main__":
    main()
