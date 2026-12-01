from scipy.io import loadmat
from scipy.integrate import cumulative_trapezoid
from pathlib import Path
import numpy as np
import pandas as pd

# Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data"
RESULT_PATH = ROOT_DIR / "results"

# Define battery identifiers
BATTERY_IDS = ["B0005", "B0006", "B0007", "B0018"]

records = []
total_samples = 0

# Analyze each battery
for battery_id in BATTERY_IDS:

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
    battery_errors = []

    # Analyze each discharge cycle
    for cycle_number, cycle in enumerate(discharge_cycles, 1):

        data = cycle["data"]

        voltage = np.asarray(data["Voltage_measured"])
        current = np.asarray(data["Current_measured"])
        time = np.asarray(data["Time"])
        capacity = float(data["Capacity"])

        # Validate the measurement data
        if (
            capacity <= 0
            or not np.isfinite(capacity)
            or len(time) < 2
            or len(current) != len(time)
            or len(voltage) != len(time)
            or not np.all(np.isfinite(time))
            or not np.all(np.isfinite(current))
            or not np.all(np.isfinite(voltage))
            or np.any(np.diff(time) < 0)
        ):
            print(f"Invalid cycle: {battery_id}/{cycle_number}")
            continue

        time = time - time[0]

        # Calculate discharged capacity
        integrated_capacity = cumulative_trapezoid(
            -current,
            time,
            initial=0
        ) / 3600

        # Calculate reference SoC and SoH
        soc = (
            1 - integrated_capacity / capacity
        ) * 100

        soh = capacity / reference_capacity * 100

        # Calculate capacity integration error
        capacity_error = (
            (integrated_capacity[-1] - capacity)
            / capacity
        ) * 100

        battery_errors.append(abs(capacity_error))
        battery_samples += len(time)

        # Store cycle-level analysis results
        records.append({
            "battery_id": battery_id,
            "cycle_number": cycle_number,
            "sample_count": len(time),
            "duration_s": time[-1],
            "minimum_voltage_v": np.min(voltage),
            "measured_capacity_ah": capacity,
            "integrated_capacity_ah": integrated_capacity[-1],
            "capacity_error_pct": capacity_error,
            "final_soc_pct": soc[-1],
            "relative_soh_pct": soh
        })

    total_samples += battery_samples

    # Display battery-level statistics
    print(f"\n--- {battery_id} ---")
    print("Discharge cycles:", len(discharge_cycles))
    print("Valid cycles:", len(battery_errors))
    print("Total samples:", battery_samples)
    print(f"Initial capacity: {reference_capacity:.4f} Ah")

    if battery_errors:
        print(
            f"Mean absolute capacity error: "
            f"{np.mean(battery_errors):.4f}%"
        )

        print(
            f"Maximum absolute capacity error: "
            f"{np.max(battery_errors):.4f}%"
        )

        print(
            "Cycles exceeding 2% error:",
            np.sum(np.array(battery_errors) > 2)
        )

# Create the analysis table
dataset_summary = pd.DataFrame(records)

# Export analysis results
output_path = RESULT_PATH / "dataset_analysis.csv"
dataset_summary.to_csv(output_path, index=False)

# Display dataset statistics
print("\n--- DATASET SUMMARY ---")
print("Total batteries:", len(BATTERY_IDS))
print("Total valid discharge cycles:", len(dataset_summary))
print("Total valid samples:", total_samples)
print("Analysis saved successfully.")
print("Output path:", output_path)