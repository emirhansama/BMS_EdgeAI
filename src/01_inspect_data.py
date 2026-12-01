from scipy.io import loadmat
from pathlib import Path
from collections import Counter

# Define project and data paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "B0005.mat"

# Load the MATLAB data file
battery_data = loadmat(DATA_PATH, simplify_cells=True)

# Access battery data and experimental records
battery = battery_data["B0005"]
cycles = battery["cycle"]

# Display general experiment information
print("Total experiment count:", len(cycles))

cycle_types = Counter(cycle["type"] for cycle in cycles)
print("Experiment types:", cycle_types)

# Filter discharge cycles
discharge_cycles = [
    cycle for cycle in cycles
    if cycle["type"] == "discharge"
]

# Select the first discharge cycle
first_discharge = discharge_cycles[0]["data"]

# Extract measurement data
voltage = first_discharge["Voltage_measured"]
current = first_discharge["Current_measured"]
temperature = first_discharge["Temperature_measured"]
time = first_discharge["Time"]
capacity = first_discharge["Capacity"]

# Display discharge cycle information
print("\n--- FIRST DISCHARGE CYCLE ---")
print("Measurement fields:", first_discharge.keys())
print("Number of samples:", len(time))
print("Discharge duration (s):", time[-1] - time[0])
print("Capacity (Ah):", capacity)

# Display the first five sensor measurements
print("\nFirst 5 measurements:")
print("Voltage (V):", voltage[:5])
print("Current (A):", current[:5])
print("Temperature (C):", temperature[:5])
print("Time (s):", time[:5])