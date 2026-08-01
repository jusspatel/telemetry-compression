import fastf1
import pandas as pd
from pathlib import Path
import sys
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))
from src.config import DATA_DIR, CHANNELS

# Enable FastF1 cache
fastf1.Cache.enable_cache(str(DATA_DIR))


def load_driver_telemetry(
    year: int,
    gp: str,
    session_type: str,
    driver: str,
    min_samples: int = 20
):
    print(f"\nLoading {year} {gp} ({session_type}) - Driver: {driver}")
    session = fastf1.get_session(year, gp, session_type)
    session.load(telemetry=True, laps=True, weather=False)

    laps = session.laps.pick_driver(driver)

    telemetry_dataset = []
    rejected = 0
    for _, lap in laps.iterlaps():
        try:
            tel = lap.get_telemetry()
            # Skip empty telemetry
            if tel.empty:
                rejected += 1
                continue

            # Ensure required channels exist
            if not all(col in tel.columns for col in CHANNELS):
                rejected += 1
                continue
            tel = tel[['Time'] + CHANNELS].copy()

            # Remove rows containing NaNs
            tel.dropna(inplace=True)
            if len(tel) < min_samples:
                rejected += 1
                continue

            metadata = {
                "Year": year,
                "Track": gp,
                "Session": session_type,
                "Driver": driver,
                "LapNumber": int(lap["LapNumber"]),
                "LapTime": lap["LapTime"],
                "NumSamples": len(tel)
            }

            telemetry_dataset.append({
                "metadata": metadata,
                "telemetry": tel
            })

        except Exception as e:
            print(f"Skipped lap {lap['LapNumber']} ({e})")
            rejected += 1

    print("=" * 50)
    print(f"Driver          : {driver}")
    print(f"Track           : {gp}")
    print(f"Total laps      : {len(laps)}")
    print(f"Valid laps      : {len(telemetry_dataset)}")
    print(f"Rejected laps   : {rejected}")

    if telemetry_dataset:
        avg_samples = sum(
            d["metadata"]["NumSamples"] for d in telemetry_dataset
        ) / len(telemetry_dataset)

        print(f"Avg samples/lap : {avg_samples:.1f}")
    return telemetry_dataset