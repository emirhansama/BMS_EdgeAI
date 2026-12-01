from scipy.io import loadmat
from scipy.integrate import cumulative_trapezoid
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

# Select the first discharge cycle
data = discharge_cycles[0]["data"]

# Extract measurement data
time = data["Time"] - data["Time"][0]
voltage = data["Voltage_measured"]
current = data["Current_measured"]
capacity = float(data["Capacity"])

# Calculate discharged capacity using numerical integration
discharged_capacity = cumulative_trapezoid(
    -current,
    time,
    initial=0
) / 3600

# Calculate State of Charge
soc = (1 - discharged_capacity / capacity) * 100

# Display calculation results
print("--- STATE OF CHARGE ANALYSIS ---")
print("Battery ID: B0005")
print("Discharge cycle: 1")
print(f"Measured capacity: {capacity:.4f} Ah")
print(f"Integrated capacity: {discharged_capacity[-1]:.4f} Ah")
print(f"Initial SoC: {soc[0]:.2f}%")
print(f"Final SoC: {soc[-1]:.2f}%")
print(f"Minimum SoC: {np.min(soc):.2f}%")

# Create the figure
fig, axes = plt.subplots(
    3, 1, figsize=(12, 9), sharex=True
)

fig.suptitle("NASA B0005 - Coulomb Counting Analysis")

# Plot voltage
axes[0].plot(time, voltage, color="blue")
axes[0].set_ylabel("Voltage (V)")
axes[0].grid(True)

# Plot discharged capacity
axes[1].plot(time, discharged_capacity, color="red")
axes[1].set_ylabel("Discharged Capacity (Ah)")
axes[1].grid(True)

# Plot State of Charge
axes[2].plot(time, soc, color="green")
axes[2].set_ylabel("State of Charge (%)")
axes[2].set_xlabel("Time (s)")
axes[2].grid(True)

# Save the figure
plt.tight_layout()

output_path = RESULT_PATH / "B0005_soc_analysis.png"
plt.savefig(output_path, dpi=300)

print("Figure saved successfully.")
print("Output path:", output_path)

# Display the figure
plt.show()