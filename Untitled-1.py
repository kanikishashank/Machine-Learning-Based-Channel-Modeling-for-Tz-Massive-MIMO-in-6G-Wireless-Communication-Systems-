# ===============================
# Simple Multi-Output Regression
# Predicts: path_loss_dB, latency_s, snr_dB, capacity_bps
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor


# ===============================
# 1. LOAD DATA
# ===============================
print("Loading data...")
data = pd.read_csv("channel_data_latency_corrected_v2.csv")
print(f"Dataset shape: {data.shape}")


# ===============================
# 2. PREPARE FEATURES AND OUTPUTS
# ===============================
# Input features
X = data[
    ['distance_m', 'freq_THz', 'tx_az', 'tx_el', 'rx_az', 'rx_el']
].copy()

# Output targets
Y = data[
    ['path_loss_dB', 'latency_s', 'snr_dB', 'capacity_bps']
].copy()

print("\nInput Features:")
print(list(X.columns))

print("\nOutput Targets:")
print(list(Y.columns))


# ===============================
# 3. TRAIN–TEST SPLIT
# ===============================
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")


# ===============================
# 4. FEATURE SCALING
# ===============================
scaler_X = RobustScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

scaler_Y = RobustScaler()
Y_train_scaled = scaler_Y.fit_transform(Y_train)
Y_test_scaled = scaler_Y.transform(Y_test)

print("\nScaling complete")


# ===============================
# 5. MODEL TRAINING
# ===============================
print("\nTraining Random Forest (Multi-Output)...")

base_model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model = MultiOutputRegressor(base_model)
model.fit(X_train_scaled, Y_train_scaled)

print("Model training complete")


# ===============================
# 6. PREDICTION
# ===============================
Y_pred_scaled = model.predict(X_test_scaled)
Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)


# ===============================
# 7. EVALUATION
# ===============================
print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)
print(f"{'Target':20s} | {'MAE':>12s} | {'R²':>10s}")
print("-" * 60)

r2_scores = []

for i, col in enumerate(Y.columns):
    mae = mean_absolute_error(Y_test[col], Y_pred[:, i])
    r2 = r2_score(Y_test[col], Y_pred[:, i])
    r2_scores.append(r2)

    print(f"{col:20s} | {mae:12.4f} | {r2:10.4f}")

print("-" * 60)
print(f"{'AVERAGE R²':20s} | {'':12s} | {np.mean(r2_scores):10.4f}")
print("=" * 60)


# ===============================
# 8. SAVE MODEL
# ===============================
model_package = {
    "model": model,
    "scaler_X": scaler_X,
    "scaler_Y": scaler_Y,
    "input_features": list(X.columns),
    "output_features": list(Y.columns)
}

with open("simple_model.pkl", "wb") as f:
    pickle.dump(model_package, f)

print("\n✓ Model saved as 'simple_model.pkl'")


# ===============================
# 9. VISUALIZATION
# ===============================
fig, axes = plt.subplots(1, len(Y.columns), figsize=(20, 4))

for i, col in enumerate(Y.columns):
    y_true = Y_test[col].values
    y_pred = Y_pred[:, i]
    r2 = r2_score(y_true, y_pred)

    axes[i].scatter(y_true, y_pred, alpha=0.5, s=20)
    axes[i].plot(
        [y_true.min(), y_true.max()],
        [y_true.min(), y_true.max()],
        "r--",
        linewidth=2
    )

    axes[i].set_xlabel("Actual")
    axes[i].set_ylabel("Predicted")
    axes[i].set_title(f"{col}\nR² = {r2:.4f}")
    axes[i].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("predictions.png", dpi=150)
plt.show()

print("\n✓ Plot saved as 'predictions.png'")
print("\nDONE ✅")
