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
        # Project one row of flow statistics into a 64-dimensional representation.
        self.stem = nn.Sequential(nn.Linear(features, 64), nn.BatchNorm1d(64), nn.SiLU())
        # Compress to 32 units, then return to 64 so that the two paths can be added.
        self.block = nn.Sequential(
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.SiLU(),
            nn.Dropout(0.20), nn.Linear(32, 64), nn.BatchNorm1d(64))
        # Return one raw logit. BCEWithLogitsLoss applies the sigmoid internally.
        self.head = nn.Sequential(nn.SiLU(), nn.Dropout(0.10), nn.Linear(64, 1))

    def forward(self, x):
        h = self.stem(x)
        # The skip path carries h directly. Remove only the output dimension, even for one row.
        return self.head(h + self.block(h)).squeeze(1)


def positive_weight(y):
    """Ratio of negatives to positives, estimated exclusively on Train."""
    # At equal per-row loss, this gives the positive and negative classes equal total weight.
    return float((len(y) - y.sum()) / y.sum())


def score(model, x):
    """Return positive-class scores with dropout off and frozen BN statistics."""
    if isinstance(model, nn.Module):
        model.eval()
        # Batch the forward pass to bound memory. Preserve order for the CSV line lookup.
        with torch.inference_mode():
            return torch.cat([model(b).sigmoid() for b in
                              torch.from_numpy(x).split(8192)]).numpy()
    # The sorted classes are 0 (benign) and 1 (attack). Keep the attack score.
    return model.predict_proba(x)[:, 1]


def fit_mlp(x, y, xv, yv, seed, lr, decay, epochs=18, patience=4):
    """Stop after four epochs with no AP improvement. Restore weights and buffers."""
    start = perf_counter()
    # Reset before construction so each grid candidate starts from the same seed.
    # This also controls dropout masks and the sequence of training permutations.
    torch.manual_seed(seed)
    model = ResidualMLP(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    # Only the training labels determine the cost of a missed positive.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight(y)))
    xx, yy = torch.from_numpy(x), torch.from_numpy(y).float()
    best_ap, best_epoch, history = -1, 0, []
    for epoch in range(1, epochs + 1):
        # Validation switches to eval mode. Re-enable dropout and BatchNorm updates here.
        model.train()
        total = 0.
        # Shuffle only the already isolated training partition.
        for batch in torch.randperm(len(y)).split(8192):
            # Each batch gets its own gradient update. The same indices pair flows and labels.
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xx.index_select(0, batch)), yy[batch])
            loss.backward()
            opt.step()
            # Weight each batch mean by its size so the short final batch counts proportionally.
            total += loss.item() * len(batch)
        # Select by validation ranking before choosing an operating threshold.
        ap = average_precision_score(yv, score(model, xv))
        history.append(dict(epoch=epoch, train_bce=total / len(y), val_ap=ap))
        if ap > best_ap:
            # Copy the weights and BatchNorm buffers now. Later updates would alter a shallow copy.
            best_state, best_epoch, best_ap = deepcopy(model.state_dict()), epoch, ap
        if epoch - best_epoch >= patience:
            break
    # The final epoch may be worse. Restore the peak before scoring or saving the model.
    model.load_state_dict(best_state)
    model.eval()
    return model, perf_counter() - start, history, best_epoch


def fit_classic(name, params, x, y, seed):
    # No random internal holdout for the tree model. Selection uses fixed Validation.
    if name == "Logistic":
        # A smaller C penalizes large coefficients more strongly. Class weights use y from Train.
        model = LogisticRegression(**params, class_weight="balanced", max_iter=2000,
                                   solver="lbfgs", tol=1e-4, random_state=seed)
    else:
        # The grid varies depth and leaf size while the learning rate stays fixed.
        model = HistGradientBoostingClassifier(
            **params, class_weight="balanced", max_iter=100, learning_rate=0.09,
            early_stopping=False, random_state=seed)
    start = perf_counter()
    # Time this fit separately from validation scoring and the rest of the grid.
    model.fit(x, y)
    return model, perf_counter() - start


def select_threshold(y, scores, budget=0.01):
    """Maximize validation recall at FPR <= 1%. Prefer lower FPR on ties."""
    # roc_curve returns rates here. Retain every distinct cutoff, including the no-alert option.
    fp, tp, cuts = roc_curve(y, scores, drop_intermediate=False)
    allowed = np.flatnonzero(fp <= budget)
    # FPR is nondecreasing along the curve. The first maximum therefore uses the lowest
    # FPR among the eligible thresholds with equal recall.
    i = allowed[np.argmax(tp[allowed])]
    # If no positive can be recovered, allow a finite all-negative rule.
    # With a >= decision rule, the maximum score itself would still trigger an alert.
    # The next representable float excludes that maximum on Validation.
    cut = cuts[i] if np.isfinite(cuts[i]) else np.nextafter(float(scores.max()), np.inf)
    return float(cut), float(fp[i]), float(tp[i])
