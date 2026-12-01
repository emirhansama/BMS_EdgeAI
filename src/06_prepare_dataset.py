from pathlib import Path
from hashlib import sha256

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.integrate import cumulative_trapezoid

# Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data"

# Define dataset configuration
BATTERY_SPLITS = {
    "B0005": "train",
    "B0006": "train",
    "B0007": "validation",
    "B0018": "test"
}

frames = []
cycle_hashes = {}
duplicate_count = 0

# Process each battery
for battery_id, split in BATTERY_SPLITS.items():

    battery_data = loadmat(
        DATA_PATH / f"{battery_id}.mat",
        simplify_cells=True
    )

    cycles = battery_data[battery_id]["cycle"]

    discharge_cycles = [
        cycle for cycle in cycles
        if cycle["type"] == "discharge"
    ]

    reference_capacity = float(
        discharge_cycles[0]["data"]["Capacity"]
    )

    battery_samples = 0

    # Process each discharge cycle
    for cycle_number, cycle in enumerate(discharge_cycles, 1):

        data = cycle["data"]

        voltage = np.asarray(
            data["Voltage_measured"], dtype=np.float64
        ).reshape(-1)

        current = np.asarray(
            data["Current_measured"], dtype=np.float64
        ).reshape(-1)

        temperature = np.asarray(
            data["Temperature_measured"], dtype=np.float64
        ).reshape(-1)

        time = np.asarray(
            data["Time"], dtype=np.float64
        ).reshape(-1)

        capacity = float(data["Capacity"])

        # Validate measurement lengths
        if not (
            len(voltage) == len(current)
            == len(temperature) == len(time)
            and len(time) >= 2
        ):
            print(
                f"Invalid sample lengths: "
                f"{battery_id}/{cycle_number}"
            )
            continue

        # Validate numerical values
        measurements = np.column_stack([
            voltage, current, temperature, time
        ])

        if (
            not np.all(np.isfinite(measurements))
            or not np.isfinite(capacity)
            or capacity <= 0
            or np.any(np.diff(time) < 0)
        ):
            print(
                f"Invalid measurements: "
                f"{battery_id}/{cycle_number}"
            )
            continue

        # Normalize the time origin
        time = time - time[0]

        # Detect identical measurement records
        fingerprint = sha256(
            measurements.tobytes()
        ).hexdigest()

        if fingerprint in cycle_hashes:
            previous_battery = cycle_hashes[fingerprint]

            if previous_battery != battery_id:
                duplicate_count += 1

                print(
                    f"Duplicate record detected: "
                    f"{previous_battery}/{battery_id}"
                )

        cycle_hashes[fingerprint] = battery_id

        # Calculate discharged capacity
        discharged_capacity = cumulative_trapezoid(
            -current,
            time,
            initial=0
        ) / 3600

        # Calculate reference State of Charge
        soc_raw = (
            1 - discharged_capacity / capacity
        ) * 100

        # Limit SoC to its physical range
        soc = np.clip(soc_raw, 0, 100)

        # Calculate relative State of Health
        soh = capacity / reference_capacity * 100

        # Create sample-level dataset
        frame = pd.DataFrame({
            "battery_id": battery_id,
            "split": split,
            "cycle_number": cycle_number,
            "sample_index": np.arange(len(time)),
            "time_s": time,
            "voltage_v": voltage,
            "current_a": current,
            "temperature_c": temperature,
            "capacity_ah": capacity,
            "discharged_capacity_ah": discharged_capacity,
            "soc_raw_pct": soc_raw,
            "soc_pct": soc,
            "relative_soh_pct": soh
        })

        frames.append(frame)

        battery_samples += len(frame)

    print(f"\n--- {battery_id} ---")
    print("Dataset split:", split)
    print("Processed samples:", battery_samples)

# Stop if cross-battery duplicate records exist
if duplicate_count > 0:
    raise RuntimeError(
        "Cross-battery duplicate records detected."
    )

# Combine all battery records
dataset = pd.concat(frames, ignore_index=True)

# Save the processed dataset
output_path = DATA_PATH / "processed_dataset.csv"

dataset.to_csv(output_path, index=False)

# Display dataset summary
print("\n--- DATASET SUMMARY ---")
print("Total samples:", len(dataset))
print("Cross-battery duplicates:", duplicate_count)
print("Missing values:", dataset.isna().sum().sum())

print("\nSamples per split:")
print(dataset["split"].value_counts())

print("\nFirst 5 samples:")
print(dataset.head().to_string(index=False))

print("\nDataset saved successfully.")
print("Output path:", output_path)