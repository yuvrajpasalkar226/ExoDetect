import os
import urllib.parse
import pandas as pd

# Official NASA Exoplanet Archive TAP API endpoint
TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# SQL-like query to fetch only the columns we need from the Kepler KOI table
QUERY = (
    "select kepid,kepoi_name,koi_disposition,koi_period,"
    "koi_time0bk,koi_duration,koi_depth "
    "from cumulative "
    "where koi_disposition in ('CONFIRMED', 'FALSE POSITIVE')"
)

OUTPUT_PATH = os.path.join("data", "koi_catalog.csv")


def main():
    print("Querying NASA Exoplanet Archive for Kepler KOI catalog...")
    encoded_query = urllib.parse.quote(QUERY)
    url = f"{TAP_URL}?query={encoded_query}&format=csv"

    # Download directly into a pandas DataFrame (table)
    df = pd.read_csv(url)
    initial_rows = len(df)

    # Drop rows missing essential timing/orbital information
    required_cols = ["kepid", "koi_period", "koi_time0bk", "koi_duration"]
    df = df.dropna(subset=required_cols).copy()

    # Keep only physically valid positive periods and durations
    df = df[(df["koi_period"] > 0) & (df["koi_duration"] > 0)].copy()

    # Convert text labels into binary integers: 1 = Planet Transit, 0 = False Positive
    df["label"] = (df["koi_disposition"] == "CONFIRMED").astype(int)

    # Save to data/koi_catalog.csv
    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    # Print scientific summary
    n_total = len(df)
    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())
    n_stars = df["kepid"].nunique()

    print(f"\nSaved clean catalog to: {OUTPUT_PATH}")
    print(f"Downloaded rows : {initial_rows}")
    print(f"Usable signals  : {n_total}")
    print(f"Unique stars    : {n_stars}")
    print(f"Confirmed (1)   : {n_pos} ({n_pos / n_total * 100:.1f}%)")
    print(f"False Pos (0)   : {n_neg} ({n_neg / n_total * 100:.1f}%)")
    print("\nFirst 5 rows:")
    print(df.head())


if __name__ == "__main__":
    main()