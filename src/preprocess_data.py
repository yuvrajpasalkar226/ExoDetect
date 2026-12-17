import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import os
import warnings
import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

# Silence verbose astronomy download warnings for a cleaner terminal
warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)

CATALOG_PATH = os.path.join("data", "koi_catalog.csv")
OUTPUT_PATH = os.path.join("data", "processed_lightcurves.npz")
PLOT_PATH = os.path.join("data", "sample_lightcurves.png")

GLOBAL_BINS = 201
LOCAL_BINS = 61


def bin_and_normalize(phase, flux, phase_min, phase_max, num_bins):
    """Bin folded light-curve points into fixed-size array and normalize."""
    edges = np.linspace(phase_min, phase_max, num_bins + 1)
    binned = np.full(num_bins, np.nan, dtype=np.float32)

    for i in range(num_bins):
        mask = (phase >= edges[i]) & (phase < edges[i + 1])
        if np.any(mask):
            binned[i] = np.median(flux[mask])

    valid = ~np.isnan(binned)
    if valid.sum() < int(0.6 * num_bins):
        return None

    x = np.arange(num_bins)
    binned[~valid] = np.interp(x[~valid], x[valid], binned[valid])

    binned = binned - np.median(binned)
    scale = np.abs(np.min(binned))
    if scale > 1e-6:
        binned = binned / scale

    return np.clip(binned, -2.0, 2.0).astype(np.float32)


def process_star(kepid, star_rows, max_quarters=2):
    """Download Kepler light curves for one star and extract views for its KOIs."""
    results = []
    try:
        search = lk.search_lightcurve(
            f"KIC {int(kepid)}",
            mission="Kepler",
            author="Kepler",
            cadence="long",
        )
        if len(search) == 0:
            return results

        lc_collection = search[:max_quarters].download_all()
        if lc_collection is None or len(lc_collection) == 0:
            return results

        lc = lc_collection.stitch().remove_nans().remove_outliers(sigma=5)
        if len(lc) < 200:
            return results
    except Exception:
        return results

    for _, row in star_rows.iterrows():
        try:
            period = float(row["koi_period"])
            t0 = float(row["koi_time0bk"])
            duration_days = float(row["koi_duration"]) / 24.0

            transit_mask = lc.create_transit_mask(
                period=period,
                transit_time=t0,
                duration=duration_days * 1.5,
            )
            lc_flat = lc.flatten(window_length=101, mask=transit_mask)

            folded = lc_flat.fold(period=period, epoch_time=t0, normalize_phase=True)
            phase = folded.phase.value
            flux = folded.flux.value

            global_view = bin_and_normalize(phase, flux, -0.5, 0.5, GLOBAL_BINS)
            if global_view is None:
                continue

            half_width = min(max(2.0 * (duration_days / period), 0.015), 0.25)
            local_view = bin_and_normalize(
                phase, flux, -half_width, half_width, LOCAL_BINS
            )
            if local_view is None:
                continue

            results.append({
                "global_view": global_view,
                "local_view": local_view,
                "label": int(row["label"]),
                "kepid": int(kepid),
                "kepoi_name": str(row["kepoi_name"]),
            })
        except Exception:
            continue

    return results


def save_dataset(records, path):
    np.savez_compressed(
        path,
        global_views=np.stack([r["global_view"] for r in records]),
        local_views=np.stack([r["local_view"] for r in records]),
        labels=np.array([r["label"] for r in records], dtype=np.int64),
        kepids=np.array([r["kepid"] for r in records], dtype=np.int64),
        kepoi_names=np.array([r["kepoi_name"] for r in records]),
    )


def plot_samples(records, path):
    pos = [r for r in records if r["label"] == 1][:2]
    neg = [r for r in records if r["label"] == 0][:2]
    samples = pos + neg
    if len(samples) < 2:
        return

    fig, axes = plt.subplots(len(samples), 2, figsize=(10, 2.5 * len(samples)))
    if len(samples) == 1:
        axes = [axes]

    for row_idx, r in enumerate(samples):
        tag = "CONFIRMED PLANET (1)" if r["label"] == 1 else "FALSE POSITIVE (0)"
        axes[row_idx][0].plot(r["global_view"], linewidth=1.2)
        axes[row_idx][0].set_title(f"{r['kepoi_name']} | {tag} — Global View")
        axes[row_idx][1].plot(r["local_view"], color="tab:orange", linewidth=1.5)
        axes[row_idx][1].set_title(f"{r['kepoi_name']} | {tag} — Local Zoom")

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Download and preprocess Kepler light curves.")
    parser.add_argument("--max-stars", type=int, default=40, help="Total unique stars to process.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel download threads.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    df = pd.read_csv(CATALOG_PATH)
    # Period <= 30 days ensures 2 quarters (~180 days) capture 6+ transits
    df = df[df["koi_period"] <= 30.0].copy()

    records = []
    processed_kepids = set()
    if os.path.exists(OUTPUT_PATH):
        existing = np.load(OUTPUT_PATH, allow_pickle=True)
        for i in range(len(existing["labels"])):
            records.append({
                "global_view": existing["global_views"][i],
                "local_view": existing["local_views"][i],
                "label": int(existing["labels"][i]),
                "kepid": int(existing["kepids"][i]),
                "kepoi_name": str(existing["kepoi_names"][i]),
            })
            processed_kepids.add(int(existing["kepids"][i]))
        print(f"Resuming: loaded {len(records)} signals from {len(processed_kepids)} stars.")

    unique_stars = df["kepid"].unique()
    rng = np.random.default_rng(args.seed)
    rng.shuffle(unique_stars)

    target_stars = [k for k in unique_stars[: args.max_stars] if int(k) not in processed_kepids]
    print(f"Processing {len(target_stars)} new stars with {args.workers} parallel workers...")

    grouped = dict(tuple(df.groupby("kepid")))
    completed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_star, k, grouped[k]): k for k in target_stars}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading Kepler Stars"):
            star_results = future.result()
            if star_results:
                records.extend(star_results)
            completed += 1

            # Auto-save progress every 20 stars
            if completed % 20 == 0 and len(records) > 0:
                save_dataset(records, OUTPUT_PATH)

    if len(records) == 0:
        print("No light curves were processed. Check internet connection.")
        return

    save_dataset(records, OUTPUT_PATH)
    plot_samples(records, PLOT_PATH)

    labels = np.array([r["label"] for r in records])
    n_stars = len(set(r["kepid"] for r in records))
    print(f"\nDone! Saved {len(records)} signals from {n_stars} unique stars to {OUTPUT_PATH}")
    print(f"Confirmed (1): {int((labels == 1).sum())} | False Positive (0): {int((labels == 0).sum())}")
    print(f"Sample plot saved to: {PLOT_PATH}")


if __name__ == "__main__":
    main()