import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

DEFAULT_DATA_PATH = os.path.join("data", "processed_lightcurves.npz")
DEFAULT_CATALOG_PATH = os.path.join("data", "koi_catalog.csv")


def extract_physics_features(period_days: float, duration_hours: float, depth_ppm: float) -> np.ndarray:
    """Build 4 log-scaled physical transit features (shared by training and live discovery)."""
    p = max(float(period_days), 1e-4)
    d_hr = max(float(duration_hours), 1e-4)
    depth = max(float(depth_ppm), 0.0)
    duty_cycle = (d_hr / 24.0) / p
    return np.array(
        [
            np.log1p(p),
            np.log1p(d_hr),
            np.log1p(depth),
            np.log1p(duty_cycle),
        ],
        dtype=np.float32,
    )


class ExoplanetDataset(Dataset):
    """PyTorch Dataset serving Global View, Local View, Physics Features, and binary label."""

    def __init__(self, global_views, local_views, phys_features, labels, augment: bool = False):
        self.global_views = global_views.astype(np.float32)
        self.local_views = local_views.astype(np.float32)
        self.phys_features = phys_features.astype(np.float32)
        self.labels = labels.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def _augment(self, g_view: np.ndarray, l_view: np.ndarray, phys: np.ndarray):
        # 1. Random horizontal flip (time-reversal symmetry of transits)
        if np.random.rand() < 0.5:
            g_view = g_view[::-1].copy()
            l_view = l_view[::-1].copy()

        # 2. Small random phase shift (-2 to +2 bins)
        shift = np.random.randint(-2, 3)
        if shift != 0:
            g_view = np.roll(g_view, shift)
            l_view = np.roll(l_view, shift)

        # 3. Small Gaussian noise on curves and physics features to prevent memorization
        g_view = g_view + np.random.normal(0.0, 0.03, size=g_view.shape).astype(np.float32)
        l_view = l_view + np.random.normal(0.0, 0.03, size=l_view.shape).astype(np.float32)
        phys = phys + np.random.normal(0.0, 0.05, size=phys.shape).astype(np.float32)

        return g_view, l_view, phys

    def __getitem__(self, idx: int):
        g_view = self.global_views[idx].copy()
        l_view = self.local_views[idx].copy()
        phys = self.phys_features[idx].copy()
        label = self.labels[idx]

        if self.augment:
            g_view, l_view, phys = self._augment(g_view, l_view, phys)

        g_tensor = torch.from_numpy(g_view).unsqueeze(0)  # [1, 201]
        l_tensor = torch.from_numpy(l_view).unsqueeze(0)  # [1, 61]
        p_tensor = torch.from_numpy(phys)                 # [4]
        y_tensor = torch.tensor(label, dtype=torch.float32)

        return g_tensor, l_tensor, p_tensor, y_tensor


def _load_physics_matrix(kepoi_names, catalog_path: str) -> np.ndarray:
    """Match each signal's kepoi_name to its physical parameters in NASA's KOI catalog."""
    df = pd.read_csv(catalog_path)
    lookup = {}
    for _, row in df.iterrows():
        name = str(row["kepoi_name"])
        p = row["koi_period"]
        d = row["koi_duration"]
        depth = row["koi_depth"]
        if pd.notna(p) and pd.notna(d) and pd.notna(depth):
            lookup[name] = extract_physics_features(p, d, depth)

    feats = []
    missing = 0
    for name in kepoi_names:
        key = str(name)
        if key in lookup:
            feats.append(lookup[key])
        else:
            feats.append(np.full(4, np.nan, dtype=np.float32))
            missing += 1

    if missing > 0:
        print(f"Note: {missing} signal(s) missing catalog physics; filling with training median.")
    return np.stack(feats)


def create_dataloaders(
    data_path: str = DEFAULT_DATA_PATH,
    catalog_path: str = DEFAULT_CATALOG_PATH,
    batch_size: int = 32,
    seed: int = 42,
):
    """
    Load dataset and split into Train (70%), Val (15%), and Test (15%)
    strictly grouped by target star (kepid) to prevent data leakage.
    """
    data = np.load(data_path, allow_pickle=True)
    global_views = data["global_views"]
    local_views = data["local_views"]
    labels = data["labels"]
    kepids = data["kepids"]
    kepoi_names = data["kepoi_names"]

    phys_raw = _load_physics_matrix(kepoi_names, catalog_path)

    # Step 1: Split off 70% Train vs 30% Temp (grouped by star)
    gss_train = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss_train.split(global_views, labels, groups=kepids))

    # Step 2: Split 30% Temp evenly into 15% Val and 15% Test (grouped by star)
    gss_val_test = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel, test_rel = next(
        gss_val_test.split(global_views[temp_idx], labels[temp_idx], groups=kepids[temp_idx])
    )
    val_idx = temp_idx[val_rel]
    test_idx = temp_idx[test_rel]

    # Strict scientific check: zero stars may appear in more than one split
    train_stars = set(kepids[train_idx])
    val_stars = set(kepids[val_idx])
    test_stars = set(kepids[test_idx])
    assert len(train_stars & val_stars) == 0, "Data leakage between train and val!"
    assert len(train_stars & test_stars) == 0, "Data leakage between train and test!"
    assert len(val_stars & test_stars) == 0, "Data leakage between val and test!"

    # Fill any NaNs and standardize physics features using TRAINING SET ONLY
    train_medians = np.nanmedian(phys_raw[train_idx], axis=0)
    nan_mask = np.isnan(phys_raw)
    if np.any(nan_mask):
        phys_raw = phys_raw.copy()
        for col in range(phys_raw.shape[1]):
            phys_raw[nan_mask[:, col], col] = train_medians[col]

    phys_mean = phys_raw[train_idx].mean(axis=0).astype(np.float32)
    phys_std = (phys_raw[train_idx].std(axis=0) + 1e-6).astype(np.float32)
    phys_norm = ((phys_raw - phys_mean) / phys_std).astype(np.float32)

    # Compute class imbalance weight from training set ONLY
    train_labels = labels[train_idx]
    n_pos = max(int((train_labels == 1).sum()), 1)
    n_neg = max(int((train_labels == 0).sum()), 1)
    pos_weight = n_neg / n_pos

    train_ds = ExoplanetDataset(
        global_views[train_idx], local_views[train_idx], phys_norm[train_idx], labels[train_idx], augment=True
    )
    val_ds = ExoplanetDataset(
        global_views[val_idx], local_views[val_idx], phys_norm[val_idx], labels[val_idx], augment=False
    )
    test_ds = ExoplanetDataset(
        global_views[test_idx], local_views[test_idx], phys_norm[test_idx], labels[test_idx], augment=False
    )

    drop_last = len(train_ds) > batch_size

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    metadata = {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "train_stars": len(train_stars),
        "val_stars": len(val_stars),
        "test_stars": len(test_stars),
        "pos_weight": pos_weight,
        "phys_mean": phys_mean.tolist(),
        "phys_std": phys_std.tolist(),
        "kepids": kepids,
        "kepoi_names": kepoi_names,
    }

    return train_loader, val_loader, test_loader, metadata


if __name__ == "__main__":
    train_loader, val_loader, test_loader, meta = create_dataloaders(batch_size=32)

    print("Multimodal Star-Grouped Split Verification:")
    print(f"  Train : {len(train_loader.dataset)} signals | {meta['train_stars']} unique stars")
    print(f"  Val   : {len(val_loader.dataset)} signals | {meta['val_stars']} unique stars")
    print(f"  Test  : {len(test_loader.dataset)} signals | {meta['test_stars']} unique stars")
    print("  Zero star overlap check : PASSED")
    print(f"  Class imbalance weight (pos_weight): {meta['pos_weight']:.2f}")

    g_b, l_b, p_b, y_b = next(iter(train_loader))
    print("\nSample training batch shapes:")
    print(f"  Global  : {tuple(g_b.shape)}")
    print(f"  Local   : {tuple(l_b.shape)}")
    print(f"  Physics : {tuple(p_b.shape)}")
    print(f"  Labels  : {tuple(y_b.shape)}")
    print("Multimodal Dataset & DataLoader self-test PASSED!")