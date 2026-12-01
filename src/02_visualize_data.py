from scipy.io import loadmat
from pathlib import Path
import matplotlib.pyplot as plt

# Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "B0005.mat"
RESULT_PATH = ROOT_DIR / "results"

print("Loading battery data...")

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

# Extract sensor measurements
voltage = data["Voltage_measured"]
current = data["Current_measured"]
temperature = data["Temperature_measured"]
time = data["Time"] - data["Time"][0]

# Create the figure
fig, axes = plt.subplots(
    3, 1, figsize=(12, 9), sharex=True
)

fig.suptitle("NASA B0005 - First Discharge Cycle")

# Voltage plot
axes[0].plot(time, voltage, color="blue")
axes[0].set_ylabel("Voltage (V)")
axes[0].grid(True)

# Current plot
axes[1].plot(time, current, color="red")
axes[1].set_ylabel("Current (A)")
axes[1].grid(True)

# Temperature plot
axes[2].plot(time, temperature, color="green")
axes[2].set_ylabel("Temperature (°C)")
axes[2].set_xlabel("Time (s)")
axes[2].grid(True)

# Save the figure
plt.tight_layout()

output_path = RESULT_PATH / "B0005_first_discharge.png"
plt.savefig(output_path, dpi=300)

print("Figure saved successfully.")
print("Output path:", output_path)
print("Displaying figure...")

plt.show()