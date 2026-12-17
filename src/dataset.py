import os
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset

DEFAULT_DATA_PATH = os.path.join("data", "processed_lightcurves.npz")


class ExoplanetDataset(Dataset):
    """PyTorch Dataset serving Global View, Local View, and binary label."""

    def __init__(self, global_views, local_views, labels, augment: bool = False):
        self.global_views = global_views.astype(np.float32)
        self.local_views = local_views.astype(np.float32)
        self.labels = labels.astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def _augment_views(self, g_view: np.ndarray, l_view: np.ndarray):
        # 1. Random horizontal flip (time-reversal symmetry of transits)
        if np.random.rand() < 0.5:
            g_view = g_view[::-1].copy()
            l_view = l_view[::-1].copy()

        # 2. Small random phase shift (-2 to +2 bins)
        shift = np.random.randint(-2, 3)
        if shift != 0:
            g_view = np.roll(g_view, shift)
            l_view = np.roll(l_view, shift)

        # 3. Tiny Gaussian noise to prevent memorizing exact telescope noise
        g_view = g_view + np.random.normal(0.0, 0.03, size=g_view.shape).astype(np.float32)
        l_view = l_view + np.random.normal(0.0, 0.03, size=l_view.shape).astype(np.float32)

        return g_view, l_view

    def __getitem__(self, idx: int):
        g_view = self.global_views[idx].copy()
        l_view = self.local_views[idx].copy()
        label = self.labels[idx]

        if self.augment:
            g_view, l_view = self._augment_views(g_view, l_view)

        # Add channel dimension for Conv1d: [length] -> [1, length]
        g_tensor = torch.from_numpy(g_view).unsqueeze(0)
        l_tensor = torch.from_numpy(l_view).unsqueeze(0)
        y_tensor = torch.tensor(label, dtype=torch.float32)

        return g_tensor, l_tensor, y_tensor


def create_dataloaders(
    data_path: str = DEFAULT_DATA_PATH,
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

    # Compute class imbalance weight from training set ONLY
    train_labels = labels[train_idx]
    n_pos = max(int((train_labels == 1).sum()), 1)
    n_neg = max(int((train_labels == 0).sum()), 1)
    pos_weight = n_neg / n_pos

    train_ds = ExoplanetDataset(global_views[train_idx], local_views[train_idx], labels[train_idx], augment=True)
    val_ds = ExoplanetDataset(global_views[val_idx], local_views[val_idx], labels[val_idx], augment=False)
    test_ds = ExoplanetDataset(global_views[test_idx], local_views[test_idx], labels[test_idx], augment=False)

    # drop_last=True only if we have more than 1 batch (prevents BatchNorm error on size-1 batch)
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
        "kepids": kepids,
        "kepoi_names": kepoi_names,
    }

    return train_loader, val_loader, test_loader, metadata


if __name__ == "__main__":
    train_loader, val_loader, test_loader, meta = create_dataloaders(batch_size=8)

    print("Star-Grouped Split Verification:")
    print(f"  Train : {len(train_loader.dataset)} signals | {meta['train_stars']} unique stars")
    print(f"  Val   : {len(val_loader.dataset)} signals | {meta['val_stars']} unique stars")
    print(f"  Test  : {len(test_loader.dataset)} signals | {meta['test_stars']} unique stars")
    print(f"  Zero star overlap check : PASSED")
    print(f"  Class imbalance weight (pos_weight): {meta['pos_weight']:.2f}")

    g_batch, l_batch, y_batch = next(iter(train_loader))
    print(f"\nSample training batch shapes:")
    print(f"  Global : {tuple(g_batch.shape)}")
    print(f"  Local  : {tuple(l_batch.shape)}")
    print(f"  Labels : {tuple(y_batch.shape)}")
    print("Dataset & DataLoader self-test PASSED!")