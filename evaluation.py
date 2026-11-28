import numpy as np


def search_metrics(result, optimum_val=None, target_val=None):
    rows = result.get("rows", [])

    best_curve = np.asarray(
        [float(r["best_val"]) for r in rows],
        dtype=float
    )

    if not len(best_curve):
        best_curve = np.asarray(
            [float(result["best_val_acc"])],
            dtype=float
        )

    out = {
        "best_val_acc": float(result["best_val_acc"]),
        "test_acc": float(result["test_acc"]),
        "search_auc": float(best_curve.mean()),
        "params": float(result["params"]),
        "flops": float(result["flops"]),
    }

    # Preserve legacy Search AUC for comparison with archived tables. For
    # beta>0 it is the objective-incumbent accuracy trajectory, not a raw
    # best-accuracy trajectory. The latter requires candidate measurements.
    out['objective_incumbent_accuracy_auc'] = float(best_curve.mean())
    if rows and all('best_seen_val' in row for row in rows):
        out['best_accuracy_auc'] = float(np.mean([
            float(row['best_seen_val']) for row in rows
        ]))
    else:
        out['best_accuracy_auc'] = None

    if optimum_val is None:
        out["final_regret"] = None
    else:
        out["final_regret"] = max(
            0.0,
            float(optimum_val - result["best_val_acc"])
        )

    if target_val is None:
        out["evaluations_to_target"] = None
        out["target_reached"] = None
    else:
        hits = np.flatnonzero(best_curve >= float(target_val))

        if len(hits):
            out["evaluations_to_target"] = int(hits[0] + 1)
            out["target_reached"] = 1
        else:
            out["evaluations_to_target"] = None
            out["target_reached"] = 0

    return out
