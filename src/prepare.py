"""Audit the eight UNB tables and construct a fixed, capture-disjoint benchmark."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

OUT = Path("results")
CACHE = Path(".cache")
ARCHIVE = Path("data/MachineLearningCSV.zip")
SHA = "c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928"
# UNB capture chronology. Files sharing a day represent different time windows.
# The position in this list determines which observation survives a duplicate.
# The machine-learning files have no timestamp column. We use the capture schedule.
GROUPS = ["Monday", "Tuesday", "Wednesday", "WebAttacks", "Infilteration",
          "Friday-WorkingHours-Morning", "PortScan", "DDos"]
PARTS = ["train", "validation", "test"]
ASSIGN = [0, 0, 0, 0, 1, 1, 2, 2]
DROP = {
    "Destination Port": "Service identifier correlated with the scheduled scenario",
    "Init_Win_bytes_forward": "Initial TCP window can fingerprint a host stack",
    "Init_Win_bytes_backward": "Initial TCP window can fingerprint a host stack",
    "min_seg_size_forward": "Stack fingerprint and implausible negative values",
    "Fwd Header Length.1": "Second copy of Fwd Header Length",
    "Label": "Ground truth only",
}


def fingerprint(frame):
    """Hash values in column order without encoding the pandas row index."""
    return pd.util.hash_pandas_object(frame, index=False).to_numpy()


# Check each of the three split pairs. A file key tests group separation,
# while a second check catches identical model inputs in different files.
def check_overlap(meta, hashes):
    """Verify both the capture assignment and the exact model inputs."""
    rows = []
    for a, b in combinations(PARTS, 2):
        left, right = meta.split.eq(a), meta.split.eq(b)
        groups = set(meta.capture[left]) & set(meta.capture[right])
        common = np.intersect1d(hashes[left], hashes[right])
        if groups or common.size:
            raise ValueError(f"Overlap between {a} and {b}")
        rows.append([a, b, len(groups), len(common)])
    return pd.DataFrame(rows, columns=["left", "right", "shared_captures", "shared_vectors"])


def balanced_indices(sizes):
    """Largest exact 14:3:3 sample. Thin evenly in source order without labels."""
    # A unit uses 20 rows. The smallest capacity divided by its quota limits all three pools.
    unit = min(n // w for n, w in zip(sizes, (14, 3, 3)))
    if unit == 0:
        raise ValueError("Insufficient data for exact proportions")
    # Explicit int64 avoids 32-bit intermediate overflow on Windows.
    return [np.arange(unit * w, dtype=np.int64) * n // (unit * w)
            for n, w in zip(sizes, (14, 3, 3))]


# Keep the source line and capture alongside the predictors for the later error audit.
def read_flows():
    # Parse one capture at a time with a common numeric dtype for raw identities.
    with ARCHIVE.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    # The reported line numbers and class totals refer to this exact archive.
    if digest != SHA:
        raise ValueError(f"Check the archive version. Observed SHA-256 {digest}")
    tables, metadata, raw_hashes = [], [], []
    with zipfile.ZipFile(ARCHIVE) as archive:
        files = [p for p in archive.namelist() if p.endswith(".csv")]
        assert len(files) == len(GROUPS)
        for group, part in zip(GROUPS, ASSIGN):
            name, = [p for p in files if group in p]
            print("Reading", name, flush=True)
            with archive.open(name) as source:
                df = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
            df.columns = df.columns.str.strip()
            assert df.columns.is_unique and len(df.columns) == 79
            labels = df.pop("Label").str.strip()
            assert labels.notna().all() and labels.ne("").all()
            # Normalize the broken dash in the web-attack names, preserving subtype.
            numeric = df.astype("float64")
            # Count repeated complete records before removing identifiers or merging labels.
            raw_hashes.append(fingerprint(numeric.assign(Label=labels)))
            labels = labels.str.replace("\ufffd", "-", regex=False)
            metadata.append(pd.DataFrame(dict(
                capture=group, split=PARTS[part], label=labels,
                csv_line=np.arange(2, 2 + len(df)), file=Path(name).name)))
            tables.append(numeric)
            assert numeric.columns.equals(tables[0].columns)
    return pd.concat(tables, ignore_index=True), pd.concat(metadata, ignore_index=True), np.concatenate(raw_hashes)


def prepare():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    data, meta, raw = read_flows()
    assert data["Fwd Header Length"].equals(data["Fwd Header Length.1"])
    counts = pd.crosstab(meta.label, meta.capture)[GROUPS]
    counts["total"] = counts.sum(axis=1)
    counts.to_csv(OUT / "raw_classes.csv")
    # Global descriptive counts never set any preprocessing parameters.
    audit = []
    for col, s in data.items():
        finite = s[np.isfinite(s)]
        modes = finite.value_counts()
        audit.append(dict(feature=col, nan=s.isna().sum(), pos_inf=np.isposinf(s).sum(),
                          neg_inf=np.isneginf(s).sum(), unique=len(modes),
                          mode_share=modes.iloc[0] / len(finite)))
    audit = pd.DataFrame(audit).set_index("feature")
    audit["constant"] = audit.unique <= 1
    audit["near_constant"] = (audit.mode_share >= 0.999) & ~audit.constant
    audit["decision"] = "Keep as flow statistic"
    # These exclusions are specified in advance. Whole-week summaries are descriptive.
    for key, reason in DROP.items():
        audit.loc[key, "decision"] = "Drop - " + reason
    x = data.drop(columns=list(DROP.keys() - {"Label"}))
    del data
    n_train = meta.split.eq("train").sum()
    # Select constants on the training captures only. Keep rare nonconstant flags.
    constant = [c for c in x if x[c].iloc[:n_train].nunique() <= 1]
    audit.loc[constant, "decision"] = "Drop - constant in training captures"
    x.drop(columns=constant, inplace=True)
    x.replace([np.inf, -np.inf], np.nan, inplace=True)
    # Signed log compression keeps zeros and negative sensor values well defined.
    # Compute the key before splitting, with no target, port or capture metadata.
    for col in x:
        v = x[col].to_numpy()
        x[col] = (np.sign(v) * np.log1p(np.abs(v))).astype("float32")
    key = pd.Series(fingerprint(x))
    # Duplicate keys keep their first occurrence even if a later label differs.
    # This favors earlier captures and changes the frequency of repeated scans.
    unique = ~key.duplicated()
    conflicting = meta.label.groupby(key).nunique().gt(1).sum()
    pools = [np.flatnonzero(unique & meta.split.eq(s)) for s in PARTS]
    sizes = list(map(len, pools))
    # Select the final training rows before fitting either transformation.
    train_idx = pools[0][balanced_indices(sizes)[0]]
    # Retain the full held-out pools until after train-only scaling. Different
    # log vectors can collapse onto one float32 input during standardization.
    idx = np.concatenate([train_idx, pools[1], pools[2]])
    assert np.all(np.diff(idx) > 0) and key.iloc[idx].is_unique
    manifest = meta.groupby(["file", "capture", "split"], sort=False).size().rename("raw").to_frame()
    manifest["distinct"] = meta[unique].groupby(["file", "capture", "split"]).size()
    meta = meta.iloc[idx].reset_index(drop=True)
    x = x.iloc[idx].reset_index(drop=True)
    y = meta.label.ne("BENIGN").to_numpy(dtype="int64")
    assert all(len(np.unique(y[meta.split.eq(s)])) == 2 for s in PARTS)
    train = meta.split.eq("train").to_numpy()
    # With captures ordered by time, the first occurrence always wins.
    # Never allow a future observation to remove a training row.
    imputer = SimpleImputer(strategy="median")
    imputer.fit(x.loc[train])
    # Transform all pools with the training medians. Fit the scaler only on filled training rows.
    filled = imputer.transform(x)
    scaler = StandardScaler().fit(filled[train])
    z = np.ascontiguousarray(scaler.transform(filled), dtype=np.float32)
    assert np.isfinite(z).all()
    # Rounding can make distinct patterns identical. Test the actual float32 inputs again.
    seen = pd.Series(fingerprint(pd.DataFrame(z))).duplicated().to_numpy()
    # Training is frozen. Discard any collision from later pools, then use
    # their spare rows to keep the exact ratio without refitting on held-out data.
    post = [np.flatnonzero(train)] + [np.flatnonzero(meta.split.eq(s) & ~seen) for s in PARTS[1:]]
    picks = balanced_indices(list(map(len, post)))
    assert len(picks[0]) == len(train_idx)
    use = np.concatenate([p[t] for p, t in zip(post, picks)])
    meta = meta.iloc[use].reset_index(drop=True)
    z, y = z[use], y[use]
    train = meta.split.eq("train").to_numpy()
    manifest["used"] = meta.groupby(["file", "capture", "split"]).size()
    manifest.to_csv(OUT / "captures.csv")
    check_overlap(meta, fingerprint(pd.DataFrame(z))).to_csv(OUT / "overlap.csv", index=False)
    # Score two distinct risks on train: target association and capture dependence.
    means = pd.DataFrame(z[train], columns=x.columns).groupby(meta.capture[train].values).mean()
    audit.loc[x.columns, "capture_mean_range_sd"] = means.max() - means.min()
    yt = y[train]
    # For a standardized column, correlation is its mean product with standardized labels.
    # Large values warrant inspection alongside the spread of capture means.
    audit.loc[x.columns, "train_corr"] = (z[train].T @ (yt - yt.mean())) / (len(yt) * yt.std())
    audit.loc[x.columns, "impute_log"] = imputer.statistics_
    audit.loc[x.columns, "center_log"] = scaler.mean_
    audit.loc[x.columns, "scale_log"] = scaler.scale_
    audit.to_csv(OUT / "features.csv")
    classes = pd.crosstab(meta.label, meta.split)[PARTS]
    classes.to_csv(OUT / "classes.csv")
    summary = dict(sha256=SHA, raw_rows=len(raw), raw_columns=79,
                   raw_duplicates=int(pd.Series(raw).duplicated().sum()),
                   repeated_feature_keys=int((~unique).sum()), conflicting_keys=int(conflicting),
                   post_scale_exclusions=int(seen[len(train_idx):].sum()),
                   ratio_exclusions=int(unique.sum() - len(use) - seen[len(train_idx):].sum()), features=z.shape[1],
                   rows=len(meta), train=int(train.sum()), validation=int((meta.split == "validation").sum()),
                   test=int((meta.split == "test").sum()))
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2))
    print(summary, classes, sep="\n", flush=True)
    # The arrays and metadata must remain in the same order for the test case lookup.
    np.save(CACHE / "X.npy", z)
    np.save(CACHE / "y.npy", y)
    meta.drop(columns="file").to_csv(CACHE / "meta.csv", index=False)


if __name__ == "__main__":
    prepare()
