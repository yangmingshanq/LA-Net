import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"


def main():
    rows = []
    for p in sorted(RES.glob("*/seed*.json")):
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print("bad json", p, e)
            continue
        t = r.get("test", {})
        v = r.get("val", {})
        shot = t.get("shot_recall", {})
        rows.append({
            "tag": p.parent.name,
            "seed": r.get("seed"),
            "params_M": round(r.get("params", 0) / 1e6, 2),
            "best_ep": r.get("best_epoch"),
            "val_f1": round(v.get("macro_f1", float("nan")), 4),
            "test_acc": round(t.get("acc", float("nan")), 4),
            "test_bacc": round(t.get("bacc", float("nan")), 4),
            "test_macroF1": round(t.get("macro_f1", float("nan")), 4),
            "test_gmean": round(t.get("gmean", float("nan")), 4),
            "test_auc": round(t.get("auc_macro", float("nan")), 4),
            "many": round(shot.get("many", float("nan")), 4),
            "medium": round(shot.get("medium", float("nan")), 4),
            "few": round(shot.get("few", float("nan")), 4),
            "min": r.get("elapsed_min"),
        })
    if not rows:
        print("no results yet")
        return
    df = pd.DataFrame(rows).sort_values(["tag", "seed"])
    df.to_csv(RES / "summary_all.csv", index=False)

    agg_cols = ["test_acc", "test_bacc", "test_macroF1", "test_gmean", "test_auc", "many", "medium", "few"]
    g = df.groupby("tag")[agg_cols].agg(["mean", "std"]).round(4)
    g.to_csv(RES / "summary_by_tag.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(df.to_string(index=False))
    print()
    print(g.to_string())


if __name__ == "__main__":
    main()
