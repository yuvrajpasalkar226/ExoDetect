import argparse
import glob
import logging
import os
import re
import warnings

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from model import ExoDetectNet
from preprocess_data import GLOBAL_BINS, LOCAL_BINS, bin_and_normalize

warnings.filterwarnings("ignore")
logging.getLogger("lightkurve").setLevel(logging.ERROR)

SOLAR_TO_EARTH_RADII = 109.076
EARTH_TO_JUPITER_RADII = 1.0 / 11.209


def to_float(val) -> float:
    """Safely convert Astropy Quantity, Time, or numpy scalar to plain Python float."""
    if hasattr(val, "value"):
        val = val.value
    if hasattr(val, "unmasked"):
        val = val.unmasked
    return float(np.asarray(val).item())


def classify_planet_size(radius_earth: float) -> str:
    """Categorize estimated planet radius in Earth radii."""
    if radius_earth < 1.25:
        return "Earth-sized / Sub-Earth"
    if radius_earth < 2.0:
        return "Super-Earth"
    if radius_earth < 4.0:
        return "Sub-Neptune"
    if radius_earth < 8.0:
        return "Neptune-sized"
    return "Gas Giant (Jupiter-sized+)"


def load_star_lightcurve(star_name: str, max_quarters: int = 2):
    """Load a star's light curve from local cache if available, otherwise NASA MAST."""
    lc_collection = None

    # 1. Fast path: check local lightkurve cache for KIC stars first
    match = re.search(r"(\d+)", star_name)
    if match and "kic" in star_name.lower():
        kepid_padded = f"{int(match.group(1)):09d}"
        cache_pattern = os.path.expanduser(
            f"~/.cache/lightkurve/mastDownload/Kepler/kplr{kepid_padded}*/*.fits"
        )
        cached_files = sorted(glob.glob(cache_pattern))
        if cached_files:
            print(f"Found {len(cached_files)} cached file(s) locally for '{star_name}'. Loading...")
            lcs = [lk.read(f) for f in cached_files[:max_quarters]]
            lc_collection = lk.LightCurveCollection(lcs)

    # 2. Online path: query NASA MAST with a 30-second timeout
    if lc_collection is None:
        try:
            from astroquery.mast import Observations
            Observations.TIMEOUT = 30
        except Exception:
            pass

        print(f"Searching NASA archive for '{star_name}' (30s timeout)...")
        search = lk.search_lightcurve(star_name, mission="Kepler", author="Kepler", cadence="long")
        if len(search) == 0:
            search = lk.search_lightcurve(star_name)
        if len(search) == 0:
            raise ValueError(f"No NASA light curves found for '{star_name}'.")

        print(f"Found {len(search)} observation(s). Downloading up to {max_quarters} quarter(s)...")
        lc_collection = search[:max_quarters].download_all()

    if lc_collection is None or len(lc_collection) == 0:
        raise ValueError("Download failed or returned empty light curve.")

    # Try reading the host star's radius (in Solar radii) from NASA FITS metadata
    star_radius_solar = None
    first_lc = lc_collection[0]
    for key in ("RADIUS", "RAD"):
        if key in first_lc.meta and first_lc.meta[key] is not None:
            try:
                r = float(first_lc.meta[key])
                if np.isfinite(r) and r > 0:
                    star_radius_solar = r
                    break
            except (TypeError, ValueError):
                pass

    lc = lc_collection.stitch().remove_nans().remove_outliers(sigma=5)
    return lc, star_radius_solar


def load_csv_lightcurve(csv_path: str):
    """Load a user-supplied CSV file containing 'time' and 'flux' columns."""
    df = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in df.columns}
    if "time" not in cols or "flux" not in cols:
        raise ValueError("CSV must contain 'time' and 'flux' columns.")

    time = df[cols["time"]].to_numpy(dtype=np.float64)
    flux = df[cols["flux"]].to_numpy(dtype=np.float64)
    mask = np.isfinite(time) & np.isfinite(flux)
    lc = lk.LightCurve(time=time[mask], flux=flux[mask]).normalize()
    return lc


def run_blind_bls_search(lc, min_period: float = 0.5, max_period: float = 25.0):
    """Automatically scan the light curve for the strongest repeating transit dip."""
    print(f"Running blind Box Least Squares (BLS) transit search ({min_period}–{max_period} days)...")
    lc_clean = lc.flatten(window_length=101).remove_nans()

    periods = np.linspace(min_period, max_period, 3000)
    bls = lc_clean.to_periodogram(method="bls", period=periods, frequency_factor=500)

    best_period = to_float(bls.period_at_max_power)
    best_t0 = to_float(bls.transit_time_at_max_power)
    best_duration = to_float(bls.duration_at_max_power)
    best_depth = max(to_float(bls.depth_at_max_power), 1e-6)

    return bls, best_period, best_t0, best_duration, best_depth


def build_model_views(lc, period_days: float, t0_days: float, duration_days: float):
    """Mask discovered transit, flatten, phase-fold, and build Global + Local views."""
    # Plain NumPy transit mask (avoids Astropy MaskedArray bug in create_transit_mask)
    time_arr = np.asarray(lc.time.value, dtype=np.float64)
    half_period = 0.5 * period_days
    transit_mask = np.abs((time_arr - t0_days + half_period) % period_days - half_period) < (
        0.75 * duration_days
    )

    lc_flat = lc.flatten(window_length=101, mask=transit_mask)
    folded = lc_flat.fold(period=period_days, epoch_time=t0_days, normalize_phase=True)

    phase = np.asarray(folded.phase.value, dtype=np.float64)
    flux = np.asarray(folded.flux.value, dtype=np.float64)

    global_view = bin_and_normalize(phase, flux, -0.5, 0.5, GLOBAL_BINS)
    half_width = min(max(2.0 * (duration_days / period_days), 0.015), 0.25)
    local_view = bin_and_normalize(phase, flux, -half_width, half_width, LOCAL_BINS)

    if global_view is None or local_view is None:
        raise ValueError("Not enough valid data points around the discovered dip to build model views.")

    return global_view, local_view


def save_discovery_plot(target_label, bls, global_view, local_view, prob, radius_earth, period_days, save_path):
    """Save a 3-panel visual discovery summary."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    bls_periods = np.asarray(bls.period.value, dtype=np.float64)
    bls_power = np.asarray(bls.power.value, dtype=np.float64)

    axes[0].plot(bls_periods, bls_power, color="tab:purple", linewidth=0.9)
    axes[0].axvline(period_days, color="red", linestyle="--", alpha=0.8, label=f"Best P={period_days:.2f}d")
    axes[0].set_title("1. Blind BLS Period Search")
    axes[0].set_xlabel("Orbital Period (days)")
    axes[0].set_ylabel("BLS Signal Power")
    axes[0].legend()

    axes[1].plot(global_view, color="tab:blue", linewidth=1.2)
    axes[1].set_title("2. Folded Global View (Full Orbit)")
    axes[1].set_xlabel("Phase Bin")
    axes[1].set_ylabel("Normalized Brightness")

    axes[2].plot(local_view, color="tab:orange", linewidth=1.5)
    axes[2].set_title("3. Folded Local Zoom (Transit Dip)")
    axes[2].set_xlabel("Zoomed Phase Bin")

    verdict = "POTENTIAL EXOPLANET CANDIDATE" if prob >= 0.5 else "LIKELY FALSE POSITIVE / NON-TRANSIT"
    fig.suptitle(
        f"ExoDetect Discovery Scan: {target_label} | Verdict: {verdict} "
        f"(Score: {prob * 100:.1f}%) | Est. Radius: ~{radius_earth:.2f} R_Earth",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Blindly scan a NASA star or brightness CSV for potential exoplanet transits."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--star", type=str, help="NASA star ID (e.g., 'KIC 4735826' or 'Kepler-10').")
    group.add_argument("--csv", type=str, help="Path to a CSV file with 'time' and 'flux' columns.")
    parser.add_argument("--star-radius", type=float, default=None, help="Parent star radius in Solar radii (optional).")
    parser.add_argument("--min-period", type=float, default=0.5, help="Minimum orbital period to search (days).")
    parser.add_argument("--max-period", type=float, default=25.0, help="Maximum orbital period to search (days).")
    parser.add_argument("--checkpoint", type=str, default=os.path.join("checkpoints", "best_model.pt"))
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Acquire light curve
    if args.star:
        target_label = args.star
        lc, nasa_star_radius = load_star_lightcurve(args.star)
    else:
        target_label = os.path.basename(args.csv)
        lc = load_csv_lightcurve(args.csv)
        nasa_star_radius = None

    # Determine star radius to use for planet-size physics calculation
    if args.star_radius is not None:
        star_radius = args.star_radius
        radius_source = "user-provided"
    elif nasa_star_radius is not None:
        star_radius = nasa_star_radius
        radius_source = "NASA FITS metadata"
    else:
        star_radius = 1.0
        radius_source = "assumed Sun-like (1.0 R_sun)"

    # 2. Blind BLS dip search
    bls, period_days, t0_days, duration_days, depth = run_blind_bls_search(
        lc, min_period=args.min_period, max_period=args.max_period
    )
    duration_hours = duration_days * 24.0

    # 3. Build dual-view inputs & run ExoDetectNet inference
    global_view, local_view = build_model_views(lc, period_days, t0_days, duration_days)

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ExoDetectNet(dropout=0.2).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    g_tensor = torch.from_numpy(global_view).unsqueeze(0).unsqueeze(0).to(device)
    l_tensor = torch.from_numpy(local_view).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(g_tensor, l_tensor)
        prob = float(torch.sigmoid(logit).item())

    # 4. Physics-based planet radius estimate from raw transit depth
    radius_ratio = np.sqrt(depth)  # Rp / R_star
    radius_earth = star_radius * SOLAR_TO_EARTH_RADII * radius_ratio
    radius_jupiter = radius_earth * EARTH_TO_JUPITER_RADII
    size_class = classify_planet_size(radius_earth)

    verdict = "POTENTIAL EXOPLANET CANDIDATE" if prob >= args.threshold else "LIKELY FALSE POSITIVE / NON-TRANSIT"

    safe_name = "".join(c if c.isalnum() else "_" for c in target_label).strip("_")
    plot_path = os.path.join("checkpoints", f"discovery_{safe_name}.png")
    save_discovery_plot(target_label, bls, global_view, local_view, prob, radius_earth, period_days, plot_path)

    print("\n" + "=" * 70)
    print(f"EXODETECT BLIND DISCOVERY REPORT — {target_label}")
    print("=" * 70)
    print(f"AI Verdict             : {verdict}")
    print(f"Transit Probability    : {prob * 100:.2f}% (threshold: {args.threshold * 100:.0f}%)")
    print("-" * 70)
    print("Discovered Signal (Blind BLS Scan):")
    print(f"  Orbital Period       : {period_days:.4f} days")
    print(f"  Transit Duration     : {duration_hours:.2f} hours")
    print(f"  Raw Transit Depth    : {depth * 100:.4f}% ({depth * 1e6:.0f} ppm)")
    print("-" * 70)
    print("Estimated Physical Properties (from brightness dip):")
    print(f"  Host Star Radius     : {star_radius:.2f} R_sun ({radius_source})")
    print(f"  Radius Ratio (Rp/R*) : {radius_ratio:.4f}")
    print(f"  Est. Planet Radius   : {radius_earth:.2f} Earth radii ({radius_jupiter:.2f} Jupiter radii)")
    print(f"  Size Category        : {size_class}")
    print("-" * 70)
    print("Scientific Note: ExoDetect flags potential transit candidates from")
    print("light-curve shape. Official planet confirmation requires follow-up")
    print("astronomical verification (e.g., radial velocity / vetting).")
    print("=" * 70)
    print(f"Discovery plot saved to: {plot_path}")


if __name__ == "__main__":
    main()