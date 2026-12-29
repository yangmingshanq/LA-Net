import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, probs, class_names, train_counts=None):
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = probs.argmax(axis=1)
    n_cls = len(class_names)

    recalls = recall_score(y_true, y_pred, average=None, labels=list(range(n_cls)), zero_division=0)
    res = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bacc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "gmean": float(np.exp(np.mean(np.log(np.clip(recalls, 1e-8, None))))),
        "per_class_recall": {c: float(r) for c, r in zip(class_names, recalls)},
        "n": int(len(y_true)),
    }
    try:
        res["auc_macro"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        res["auc_macro"] = float("nan")

    res["confusion"] = confusion_matrix(y_true, y_pred, labels=list(range(n_cls))).tolist()

    if train_counts is not None:
        counts = np.asarray(train_counts)
        order = np.argsort(-counts)

        groups = {"many": order[:3].tolist(), "medium": order[3:5].tolist(), "few": order[5:].tolist()}
        res["shot_groups"] = {
            g: [class_names[i] for i in idxs] for g, idxs in groups.items()
        }
        res["shot_recall"] = {
            g: float(np.mean([recalls[i] for i in idxs])) for g, idxs in groups.items()
        }
    return res
