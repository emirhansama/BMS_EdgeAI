from pathlib import Path
import json

import numpy as np
import pandas as pd

# Define project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data"
MODEL_PATH = ROOT_DIR / "models"

# Load the processed dataset
dataset = pd.read_csv(
    DATA_PATH / "processed_dataset.csv"
)

# Define model inputs and targets
FEATURES = [
    "voltage_v",
    "current_a",
    "temperature_c"
]

TARGETS = [
    "soc_pct",
    "relative_soh_pct"
]

# Separate dataset splits
train = dataset[dataset["split"] == "train"]
validation = dataset[dataset["split"] == "validation"]
test = dataset[dataset["split"] == "test"]

# Extract input matrices
X_train = train[FEATURES].to_numpy(dtype=np.float64)
X_val = validation[FEATURES].to_numpy(dtype=np.float64)
X_test = test[FEATURES].to_numpy(dtype=np.float64)

# Extract and scale target matrices
Y_train = train[TARGETS].to_numpy(dtype=np.float32) / 100
Y_val = validation[TARGETS].to_numpy(dtype=np.float32) / 100
Y_test = test[TARGETS].to_numpy(dtype=np.float32) / 100

# Calculate normalization parameters using training data
mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)

# Validate standard deviation
if np.any(std == 0):
    raise ValueError("A feature has zero standard deviation.")

# Normalize input matrices
X_train = ((X_train - mean) / std).astype(np.float32)
X_val = ((X_val - mean) / std).astype(np.float32)
X_test = ((X_test - mean) / std).astype(np.float32)

# Save normalization parameters
normalization_parameters = {
    "features": FEATURES,
    "targets": TARGETS,
    "mean": mean.tolist(),
    "std": std.tolist(),
    "target_scale": 100.0
}

with open(
    MODEL_PATH / "normalization_parameters.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        normalization_parameters,
        file,
        indent=4
    )

# Save normalized training arrays
np.savez_compressed(
    DATA_PATH / "normalized_dataset.npz",
    X_train=X_train,
    Y_train=Y_train,
    X_val=X_val,
    Y_val=Y_val,
    X_test=X_test,
    Y_test=Y_test
)

# Display normalization parameters
print("--- NORMALIZATION PARAMETERS ---")

for index, feature in enumerate(FEATURES):
    print(
        f"{feature}: "
        f"mean={mean[index]:.6f}, "
        f"std={std[index]:.6f}"
    )

# Display dataset dimensions
print("\n--- DATASET SHAPES ---")
print("X_train:", X_train.shape)
print("Y_train:", Y_train.shape)
print("X_val:", X_val.shape)
print("Y_val:", Y_val.shape)
print("X_test:", X_test.shape)
print("Y_test:", Y_test.shape)

# Verify training data normalization
print("\n--- NORMALIZATION VERIFICATION ---")

print(
    "Training mean:",
    np.round(np.mean(X_train, axis=0), 5)
)

print(
    "Training standard deviation:",
    np.round(np.std(X_train, axis=0), 5)
)

print("\nNormalization completed successfully.")
print("Normalized dataset saved.")
print("Normalization parameters saved.")