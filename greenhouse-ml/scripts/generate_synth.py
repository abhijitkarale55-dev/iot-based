import argparse
import math
import random
from datetime import datetime, timedelta
from typing import Tuple

import numpy as np
import pandas as pd
from pathlib import Path


def simulate_environment(num_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Time progression for timestamp and hour_of_day
    start_time = datetime.now().replace(minute=0, second=0, microsecond=0) - timedelta(hours=num_rows // 60)
    timestamps = [start_time + timedelta(minutes=i) for i in range(num_rows)]
    hour_of_day = np.array([ts.hour for ts in timestamps], dtype=np.int32)

    # Temperature: daily sinusoid + noise (15-35 C)
    temp = 25 + 7 * np.sin(2 * np.pi * (hour_of_day + rng.normal(0, 0.5, num_rows)) / 24.0) + rng.normal(0, 1.5, num_rows)
    temp = np.clip(temp, 10, 45)

    # Humidity: inversely correlated with temp + noise (30-90 %)
    hum = 70 - 0.8 * (temp - 25) + rng.normal(0, 5, num_rows)
    hum = np.clip(hum, 20, 95)

    # Soil moisture ADC: higher value = drier (ESP32 ADC 0-4095). Simulate slow drift + events.
    soil = np.empty(num_rows)
    soil[0] = rng.uniform(1000, 2000)
    for i in range(1, num_rows):
        # Natural drying over time; faster when temp high / humidity low
        drying = 0.8 + 0.02 * max(0, temp[i] - 25) + 0.02 * max(0, 60 - hum[i])
        soil[i] = soil[i - 1] + drying + rng.normal(0, 5)

        # Random watering events decrease soil value sharply
        if rng.random() < 0.01:
            soil[i] -= rng.uniform(300, 800)

        # Clamp realistic range
        soil[i] = float(np.clip(soil[i], 600, 3600))

    # Gas sensor ADC: baseline with occasional spikes (air quality issues)
    gas = rng.normal(300, 40, num_rows)
    spikes = rng.choice([0, 1], size=num_rows, p=[0.98, 0.02])
    gas += spikes * rng.uniform(150, 500, size=num_rows)
    gas = np.clip(gas, 100, 4095)

    # Motion (PIR): mostly zero, occasional ones
    motion = rng.choice([0, 1], size=num_rows, p=[0.9, 0.1])

    # Label generation: probability of needing water increases with dryness/high temp/low humidity
    # Also avoid watering deep night hours unless extremely dry.
    dryness_norm = (soil - 1200) / (3200 - 1200)
    temp_norm = (temp - 20) / 10.0
    hum_norm = (60 - hum) / 30.0
    hour_penalty = np.where((hour_of_day < 6) | (hour_of_day > 22), -0.8, 0.0)

    logit = -0.5 + 2.2 * dryness_norm + 0.6 * temp_norm + 0.5 * hum_norm + hour_penalty
    prob = 1 / (1 + np.exp(-logit))
    water_needed = (np.random.default_rng(seed + 1).random(num_rows) < prob).astype(int)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "soilADC": soil.astype(int),
            "humidity": hum.astype(float),
            "temp": temp.astype(float),
            "gasADC": gas.astype(int),
            "hour_of_day": hour_of_day,
            "motion": motion.astype(int),
            "water_needed": water_needed,
        }
    )

    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic greenhouse dataset")
    parser.add_argument("--rows", type=int, default=4000)
    parser.add_argument("--out", type=str, default="data/greenhouse_data.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = simulate_environment(args.rows, args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write CSV
    df.to_csv(str(out_path), index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()

