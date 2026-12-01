from scipy.io import loadmat
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "B0005.mat"
RESULT_PATH = ROOT_DIR / "results"

# Load battery data
battery_data = loadmat(DATA_PATH, simplify_cells=True)
cycles = battery_data["B0005"]["cycle"]

# Filter discharge cycles
discharge_cycles = [
    cycle for cycle in cycles
    if cycle["type"] == "discharge"
]

# Extract capacity measurements
capacities = np.array([
    cycle["data"]["Capacity"]
    for cycle in discharge_cycles
])

# Generate discharge cycle numbers
cycle_numbers = np.arange(1, len(capacities) + 1)

# Define the reference capacity
reference_capacity = capacities[0]

# Calculate relative State of Health
soh = (capacities / reference_capacity) * 100

# Display battery aging information
print("--- BATTERY AGING ANALYSIS ---")
print("Battery ID: B0005")
print("Total discharge cycles:", len(capacities))
print(f"Initial capacity: {capacities[0]:.4f} Ah")
print(f"Final capacity: {capacities[-1]:.4f} Ah")
print(f"Final relative SoH: {soh[-1]:.2f}%")
print(f"Capacity loss: {100 - soh[-1]:.2f}%")

# Create the figure
fig, axes = plt.subplots(
    2, 1, figsize=(12, 8), sharex=True
)

fig.suptitle("NASA B0005 - Battery Aging Analysis")

# Plot capacity degradation
axes[0].plot(
    cycle_numbers, capacities,
    color="blue", label="Measured Capacity"
)

axes[0].set_ylabel("Capacity (Ah)")
axes[0].legend()
axes[0].grid(True)

# Plot State of Health
axes[1].plot(
    cycle_numbers, soh,
    color="green", label="Relative SoH"
)

axes[1].axhline(
    y=80, color="red",
    linestyle="--", label="80% Reference Threshold"
)

axes[1].set_ylabel("State of Health (%)")
axes[1].set_xlabel("Discharge Cycle")
axes[1].legend()
axes[1].grid(True)

# Save the figure
plt.tight_layout()

output_path = RESULT_PATH / "B0005_battery_aging.png"
plt.savefig(output_path, dpi=300)

print("Figure saved successfully.")
print("Output path:", output_path)

# Display the figure
plt.show()