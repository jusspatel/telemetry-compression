"""
Download Nasim435/Zandvoort-Lap-data (100 Hz Assetto Corsa telemetry, McLaren F1 GTR)
into data/zandvoort_100hz.csv and inspect its exact schema and ranges.

Requires: pip install datasets
"""

from pathlib import Path

from datasets import load_dataset


def main() -> None:
    out_path = Path("data") / "zandvoort_100hz.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading Nasim435/Zandvoort-Lap-data from Hugging Face...")
    ds = load_dataset("Nasim435/Zandvoort-Lap-data")
    split = "train" if "train" in ds else list(ds.keys())[0]
    df = ds[split].to_pandas()

    df.to_csv(out_path, index=False)
    print(f"Saved {len(df):,} rows x {len(df.columns)} cols to {out_path}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nSample ranges for core channels:")
    for col in ["speed_kmh", "rpms", "throttle", "brake", "gear", "steer_angle", "lap_progress"]:
        if col in df.columns:
            print(f"  {col:<14}: min={df[col].min():.3f}, max={df[col].max():.3f}, nulls={int(df[col].isna().sum())}")


if __name__ == "__main__":
    main()
