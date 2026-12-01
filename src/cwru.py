"""Shared loader / windowing / features / 1D-CNN for the CWRU bearing project.

Same code as the setup cells of notebooks 01-04 (notebooks are self-contained
so they also run on Kaggle). Kept here for local reuse.
"""

import hashlib
import os
import urllib.request
from pathlib import Path

# nbconvert executes with cwd = the notebook's folder; run from the project
# root instead (on Kaggle the cwd is already /kaggle/working, so this is a no-op).
if Path.cwd().name == "notebooks":
    os.chdir("..")

import numpy as np
import pandas as pd

FS = 12000            # sampling rate of the 12 kHz drive-end recordings (Hz)
WINDOW = 2048         # samples per window (~0.171 s)
WINDOWS_PER_FILE = 58  # evenly spaced windows per file (balances the classes)
SEED = 42
np.random.seed(SEED)

CWRU_BASE = "https://engineering.case.edu/sites/default/files"
# file number -> (fault class, fault diameter in inches or None, motor load in HP)
FILES = {}
for _load, _n in enumerate([97, 98, 99, 100]):
    FILES[_n] = ("Normal", None, _load)
for _size, _base in [(0.007, 105), (0.014, 169), (0.021, 209)]:
    for _load in range(4):
        FILES[_base + _load] = ("IR", _size, _load)
for _size, _base in [(0.007, 118), (0.014, 185), (0.021, 222)]:
    for _load in range(4):
        FILES[_base + _load] = ("Ball", _size, _load)
for _size, _base in [(0.007, 130), (0.014, 197), (0.021, 234)]:
    for _load in range(4):
        FILES[_base + _load] = ("OR", _size, _load)
LABELS = ["Normal", "IR", "Ball", "OR"]
SHA97 = "16bf48babcf1c7ac224bc1a81cd9eafdb27e42d5cf559761907e067e8eeadf3c"


def find_data_dir():
    """Local data dir if present, else ./data (created + downloaded into)."""
    if os.environ.get("BEARING_DATA"):
        return Path(os.environ["BEARING_DATA"])
    for cand in [Path("data"), Path("/kaggle/working/data"), Path.cwd() / "data"]:
        if (cand / "97.mat").exists():
            return cand
    return Path("data")


def download_subset(data_dir):
    """Download the 40 .mat files from CWRU (skips files already present)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for n in sorted(FILES):
        dest = data_dir / f"{n}.mat"
        if dest.exists() and dest.stat().st_size > 1_000_000:
            continue
        url = f"{CWRU_BASE}/{n}.mat"
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, dest)
                break
            except Exception as e:
                print(f"  {n}.mat attempt {attempt + 1} failed: {e}")
        else:
            raise RuntimeError(f"could not download {url}")
    # verify the one file whose hash was checked on 2026-11-30
    h = hashlib.sha256((data_dir / "97.mat").read_bytes()).hexdigest()
    assert h == SHA97, f"97.mat hash mismatch: {h}"
    print(f"downloaded/verified {len(FILES)} files in {data_dir} "
          f"({sum((data_dir / f'{n}.mat').stat().st_size for n in FILES) / 1e6:.0f} MB)")


def load_de_signal(path):
    """Drive-end accelerometer trace + RPM from one CWRU .mat file.

    Real-data quirks (found 2026-11-30): 98.mat and 99.mat carry no RPM
    variable, and 99.mat also contains the X098_* variables, so the DE key
    is matched on the file number, not by suffix alone. RPM is None when
    absent (the CWRU load table gives 1797/1772/1750/1730 RPM for loads
    0-3 HP).
    """
    from scipy.io import loadmat
    m = loadmat(path)
    n = int(Path(path).stem)
    de_key = f"X{n:03d}_DE_time"
    if de_key not in m:
        de_key = [k for k in m if k.endswith("_DE_time")][0]
    rpm_keys = [k for k in m if k.endswith("RPM")]
    rpm = int(np.asarray(m[rpm_keys[0]]).ravel()[0]) if rpm_keys else None
    x = np.asarray(m[de_key], dtype=np.float64).ravel()
    return x, rpm


def window_signal(x, window=WINDOW, n_windows=WINDOWS_PER_FILE):
    """Evenly spaced non-overlapping windows covering the whole recording."""
    starts = np.linspace(0, len(x) - window, n_windows).astype(int)
    return np.stack([x[s:s + window] for s in starts])


def build_windows(data_dir):
    """All windows + metadata. Returns X (n, 2048), meta DataFrame."""
    rows, Xs = [], []
    for n in sorted(FILES):
        label, size, load = FILES[n]
        x, rpm = load_de_signal(Path(data_dir) / f"{n}.mat")
        w = window_signal(x)
        Xs.append(w)
        for i in range(len(w)):
            rows.append({"file": n, "label": label, "size": size,
                         "load": load, "rpm": rpm, "window": i})
    X = np.concatenate(Xs)
    meta = pd.DataFrame(rows)
    assert len(meta) == len(X)
    # Balance the classes: Normal has only 4 files (232 windows) while each
    # fault class has 12 files (696 windows). Keep all 232 Normal windows
    # and take an evenly spaced 232 of each fault class's windows, so every
    # file, fault size and load stays represented in proportion.
    keep = []
    n_min = int(meta["label"].value_counts().min())
    for _lab, _idx in meta.groupby("label").groups.items():
        _idx = np.asarray(sorted(_idx))
        if len(_idx) > n_min:
            _idx = _idx[np.linspace(0, len(_idx) - 1, n_min).astype(int)]
        keep.append(_idx)
    keep = np.sort(np.concatenate(keep))
    return X[keep], meta.iloc[keep].reset_index(drop=True)


if __name__ == "__main__":
    DATA_DIR = find_data_dir()
    download_subset(DATA_DIR)
    X, META = build_windows(DATA_DIR)
    print("windows:", X.shape, " files:", META["file"].nunique())
    print(META["label"].value_counts().to_string())


from scipy import stats


def window_features(x, fs=FS):
    """Handcrafted features for one window: time-domain + FFT bands."""
    x = np.asarray(x, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x ** 2)))
    spec = np.abs(np.fft.rfft(x - x.mean()))
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    total = spec.sum() + 1e-12
    bands = [(0, 500), (500, 1000), (1000, 2000),
             (2000, 3000), (3000, 4000), (4000, 6000)]
    feats = {
        "mean": float(x.mean()), "std": float(x.std()),
        "min": float(x.min()), "max": float(x.max()),
        "rms": rms, "ptp": float(x.max() - x.min()),
        "skew": float(stats.skew(x)), "kurtosis": float(stats.kurtosis(x)),
        "crest": float(np.abs(x).max() / (rms + 1e-12)),
        "zcr": float(np.mean(np.abs(np.diff(np.sign(x)))) / 2),
        "median_abs": float(np.median(np.abs(x))),
    }
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs < hi)
        feats[f"band_{lo}_{hi}"] = float(spec[m].sum() / total)
    feats["spec_centroid"] = float((freqs * spec).sum() / total)
    feats["dom_freq"] = float(freqs[int(np.argmax(spec))])
    return feats


def build_feature_table(X):
    return pd.DataFrame([window_features(w) for w in X])


import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FaultCNN(nn.Module):
    """Small 1D-CNN: strided convs shrink 2048 -> 64 steps, then pooling."""

    def __init__(self, n_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 16, stride=4, padding=6), nn.BatchNorm1d(32),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 8, stride=2, padding=3), nn.BatchNorm1d(64),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, stride=1, padding=2), nn.BatchNorm1d(128),
            nn.ReLU(), nn.AdaptiveAvgPool1d(4),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4, 128), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.net(x))


def train_cnn(Xtr, ytr, Xte, yte, epochs=15, batch=64, lr=1e-3,
              seed=SEED, verbose=True):
    """Train on (Xtr, ytr), evaluate on (Xte, yte). Windows are z-scored
    per window first. Returns (model, history dict, test predictions)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    mu, sd = Xtr.mean(axis=1, keepdims=True), Xtr.std(axis=1, keepdims=True) + 1e-9
    xtr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32).unsqueeze(1)
    xte = torch.tensor((Xte - Xte.mean(axis=1, keepdims=True))
                       / (Xte.std(axis=1, keepdims=True) + 1e-9),
                       dtype=torch.float32).unsqueeze(1)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    yte_t = torch.tensor(yte, dtype=torch.long)
    dl = DataLoader(TensorDataset(xtr, ytr_t), batch_size=batch, shuffle=True)
    model = FaultCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    hist = {"loss": [], "train_acc": [], "test_acc": []}
    for ep in range(epochs):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(yb)
            correct += int((out.argmax(1) == yb).sum())
            n += len(yb)
        model.eval()
        with torch.no_grad():
            pred = model(xte.to(device)).argmax(1).cpu().numpy()
        test_acc = float((pred == yte).mean())
        hist["loss"].append(tot / n)
        hist["train_acc"].append(correct / n)
        hist["test_acc"].append(test_acc)
        if verbose and (ep % 5 == 0 or ep == epochs - 1):
            print(f"  epoch {ep + 1}/{epochs} loss {tot / n:.4f} "
                  f"train_acc {correct / n:.3f} test_acc {test_acc:.3f}")
    print("device:", device, "| final test acc:", round(test_acc, 4))
    return model, hist, pred
