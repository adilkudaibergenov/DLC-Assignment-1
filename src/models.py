"""Train-only fitting and validation-only selection for the three detectors."""
from copy import deepcopy
from time import perf_counter

import numpy as np
import torch
from torch import nn
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


class ResidualMLP(nn.Module):
    """A normalized stem plus a residual block with a 32-unit bottleneck."""
    def __init__(self, features):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(features, 64), nn.BatchNorm1d(64), nn.SiLU())
        self.block = nn.Sequential(
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.SiLU(),
            nn.Dropout(0.20), nn.Linear(32, 64), nn.BatchNorm1d(64))
        self.head = nn.Sequential(nn.SiLU(), nn.Dropout(0.10), nn.Linear(64, 1))

    def forward(self, x):
        h = self.stem(x)
        return self.head(h + self.block(h)).squeeze(1)


def positive_weight(y):
    """Ratio of negatives to positives, estimated exclusively on Train."""
    return float((len(y) - y.sum()) / y.sum())


def score(model, x):
    """Return positive-class scores with dropout off and frozen BN statistics."""
    if isinstance(model, nn.Module):
        model.eval()
        with torch.inference_mode():
            return torch.cat([model(b).sigmoid() for b in
                              torch.from_numpy(x).split(8192)]).numpy()
    return model.predict_proba(x)[:, 1]


def fit_mlp(x, y, xv, yv, seed, lr, decay, epochs=18, patience=4):
    """Stop after four epochs with no AP improvement. Restore weights and buffers."""
    start = perf_counter()
    torch.manual_seed(seed)
    model = ResidualMLP(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight(y)))
    xx, yy = torch.from_numpy(x), torch.from_numpy(y).float()
    best_ap, best_epoch, history = -1, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        # Shuffle only the already isolated training partition.
        for batch in torch.randperm(len(y)).split(8192):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xx.index_select(0, batch)), yy[batch])
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        ap = average_precision_score(yv, score(model, xv))
        history.append(dict(epoch=epoch, train_bce=total / len(y), val_ap=ap))
        if ap > best_ap:
            best_state, best_epoch, best_ap = deepcopy(model.state_dict()), epoch, ap
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, perf_counter() - start, history, best_epoch


def fit_classic(name, params, x, y, seed):
    # No random internal holdout for the tree model. Selection uses fixed Validation.
    if name == "Logistic":
        model = LogisticRegression(**params, class_weight="balanced", max_iter=2000,
                                   solver="lbfgs", tol=1e-4, random_state=seed)
    else:
        model = HistGradientBoostingClassifier(
            **params, class_weight="balanced", max_iter=100, learning_rate=0.09,
            early_stopping=False, random_state=seed)
    start = perf_counter()
    model.fit(x, y)
    return model, perf_counter() - start


def select_threshold(y, scores, budget=0.01):
    """Maximize validation recall at FPR <= 1%. Prefer lower FPR on ties."""
    fp, tp, cuts = roc_curve(y, scores, drop_intermediate=False)
    allowed = np.flatnonzero(fp <= budget)
    i = allowed[np.argmax(tp[allowed])]
    # If no positive can be recovered, allow a finite all-negative rule.
    cut = cuts[i] if np.isfinite(cuts[i]) else np.nextafter(float(scores.max()), np.inf)
    return float(cut), float(fp[i]), float(tp[i])
