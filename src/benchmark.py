"""Select on validation, freeze every model, then evaluate on the unseen captures."""
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import sklearn
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, precision_recall_curve)
from threadpoolctl import threadpool_limits

from .models import fit_classic, fit_mlp, score, select_threshold
from .prepare import OUT, CACHE

SEEDS = [42, 1024, 2026]
GRID = {
    "MLP": [dict(lr=r, decay=d) for r in (0.001, 0.003) for d in (0.0001, 0.01)],
    "HistGB": [dict(max_depth=d, min_samples_leaf=m) for d, m in [(4, 100), (8, 30), (8, 100)]],
    "Logistic": [dict(C=c) for c in (0.01, 0.1, 1.0)],
}


def metrics(y, p, t):
    """Always classify with the previously frozen threshold, including on slices."""
    pred = p.astype(float) >= t
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), prevalence=y.mean(), ap=average_precision_score(y, p),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), fpr=fp / (fp + tn),
                macro_f1=f1_score(y, pred, average="macro"),
                weighted_f1=f1_score(y, pred, average="weighted"),
                tn=tn, fp=fp, fn=fn, tp=tp)


def latency(model, x):
    # Same 1,000 preprocessed rows per call. Warm-up excluded, median of 21 calls.
    xb = x[np.linspace(0, len(x) - 1, 1000, dtype=int)]
    score(model, xb)
    durations = []
    for _ in range(21):
        start = perf_counter()
        score(model, xb)
        durations.append(1000 * (perf_counter() - start))
    return median(durations)


def train_all(x, y, xv, yv):
    """Grid search on seed 42. Repeat selected configuration under two fresh seeds."""
    runs, curves, locked = [], [], []
    for name, grid in GRID.items():
        for seed in SEEDS:
            candidates = []
            for params in (grid if seed == SEEDS[0] else [chosen]):
                print(name, seed, params, flush=True)
                config = json.dumps(params, sort_keys=True)
                if name == "MLP":
                    model, elapsed, history, epoch = fit_mlp(x, y, xv, yv, seed, **params)
                    curves.extend(dict(seed=seed, config=config, **h) for h in history)
                else:
                    model, elapsed = fit_classic(name, params, x, y, seed)
                    epoch = None
                pv = score(model, xv)
                ap = average_precision_score(yv, pv)
                cut, fpr, recall = select_threshold(yv, pv)
                if name == "MLP":
                    assert np.isclose(ap, history[epoch - 1]["val_ap"])
                record = dict(model=name, seed=seed, config=config, val_ap=ap,
                              threshold=cut, val_fpr=fpr, val_recall=recall,
                              train_s=elapsed, best_epoch=epoch, selected=False)
                print(record, flush=True)
                runs.append(record)
                candidates.append((record, model, params))
            best, model, chosen = max(candidates, key=lambda c: c[0]["val_ap"])
            best["selected"] = True
            if name == "MLP":
                torch.save(model.state_dict(), CACHE / f"mlp_{seed}.pt")
            locked.append((best, model))
            pd.DataFrame(runs).to_csv(OUT / "validation.csv", index=False)
            pd.DataFrame(curves).to_csv(OUT / "history.csv", index=False)
    return locked


def evaluate(locked, xt, yt, meta, names):
    """Separate shared test metrics from scenario-specific failure modes."""
    results, slices, pr_points = [], [], []
    predictions = meta.reset_index(drop=True).copy()
    for record, model in locked:
        label, seed, t = record["model"], record["seed"], record["threshold"]
        p = score(model, xt)
        base = dict(model=label, seed=seed, threshold=t)
        params = sum(v.numel() for v in model.parameters() if v.requires_grad) if label == "MLP" else None
        results.append(dict(**base, **metrics(yt, p, t), train_s=record["train_s"],
                            ms_per_1000=latency(model, xt), parameters=params))
        for group in ("PortScan", "DDos"):
            mask = meta.capture.eq(group).to_numpy()
            slices.append(dict(**base, capture=group, **metrics(yt[mask], p[mask], t)))
        if seed == SEEDS[0]:
            predictions[label] = p
            predictions[label + "_alarm"] = (p.astype(float) >= t).astype(int)
            prec, rec, _ = precision_recall_curve(yt, p)
            take = np.unique(np.linspace(0, len(prec)-1, 1500, dtype=int))
            pr_points.extend(dict(model=label, precision=prec[i], recall=rec[i]) for i in take)
    pd.DataFrame(results).to_csv(OUT / "runs.csv", index=False)
    pd.DataFrame(slices).to_csv(OUT / "slices.csv", index=False)
    pd.DataFrame(pr_points).to_csv(OUT / "pr.csv", index=False)
    # Store a small set of actual mistakes with their signed standardized features.
    # Choose examples by fixed rules, keeping the original CSV line number for audit.
    miss = predictions.MLP_alarm.eq(0) & (yt == 1)
    false = predictions.MLP_alarm.eq(1) & (yt == 0)
    disagree = predictions.MLP_alarm.ne(predictions.HistGB_alarm)
    selected = []
    for case, mask in [("Scan miss", miss & predictions.label.eq("PortScan")),
                       ("DDoS miss", miss & predictions.label.eq("DDoS")),
                       ("False alarm", false), ("Disagreement", disagree)]:
        pool = predictions[mask].drop(index=selected, errors="ignore")
        if len(pool):
            selected.append(pool.sort_values("MLP").index[len(pool)//2])
            predictions.loc[selected[-1], "case"] = case
    rows = predictions.loc[selected].reset_index(drop=True)
    for feature in ["Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                    "Bwd Packet Length Max", "Flow Packets/s", "Average Packet Size"]:
        j = names.index(feature)
        rows[feature + " (z)"] = xt[selected, j]
    rows.to_csv(OUT / "cases.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


def benchmark():
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    env = dict(python=platform.python_version(), os=platform.system(), cpu=platform.processor(),
               threads=4, torch=torch.__version__, numpy=np.__version__,
               pandas=pd.__version__, sklearn=sklearn.__version__)
    (OUT / "runtime.json").write_text(json.dumps(env, indent=2))
    audit = json.loads((OUT / "audit.json").read_text())
    a, b = audit["train"], audit["train"] + audit["validation"]
    x, y = [np.load(CACHE / f"{v}.npy") for v in ("X", "y")]
    names = pd.read_csv(OUT / "features.csv").query("decision == 'Keep as flow statistic'").feature.tolist()
    assert x.shape == (len(y), len(names))
    assert 0 < y[:a].sum() < a and 0 < y[a:b].sum() < b-a
    with threadpool_limits(limits=4):
        locked = train_all(x[:a], y[:a], x[a:b], y[a:b])
        meta = pd.read_csv(CACHE / "meta.csv").iloc[b:]
        assert meta.split.eq("test").all()
        evaluate(locked, x[b:], y[b:], meta, names)


if __name__ == "__main__":
    benchmark()
