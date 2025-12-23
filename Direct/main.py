import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt


def create_direct_data(data, window_size = 5, target_size = 3):
    i = 1
    while i < window_size:
        data["co2_{}".format(i)] = data["co2"].shift(-i)
        i += 1

    i = 0
    while i < target_size:
        data["target_{}".format(i)] = data["co2"].shift(-i-window_size)
        i += 1

    data["target"] = data["co2"].shift(-i)
    data = data.dropna(axis = 0)
    return data


#Read & preprocess data_
data = pd.read_csv("co2.csv")
data["time"] = pd.to_datetime(data["time"])
data["co2"] = data["co2"].interpolate() # Fill missing value by interpolation

#Split & create direct data_
window_size = 5
target_size = 3
data = create_direct_data(data, window_size, target_size)
x = data.drop(["time"] + ["target_{}".format(i) for i in range(target_size)], axis = 1)
y = data[["target_{}".format(i) for i in range(target_size)]]

train_size = 0.8
num_samples = len(x)
x_train = x[:int(num_samples * train_size)]
y_train = y[:int(num_samples * train_size)]
x_test = x[int(num_samples * train_size):]
y_test = y[int(num_samples * train_size):]

#Train & evaluate model_
regs = [LinearRegression() for _ in range(target_size)]
for i, reg in enumerate(regs):
    reg.fit(x_train, y_train["target_{}".format(i)])

r2 = []
mae = []
mse = []
y_predictions = []

for i, reg in enumerate(regs):
    y_predict = reg.predict(x_test)
    y_predictions.append(y_predict)
    r2.append(r2_score(y_test["target_{}".format(i)], y_predict))
    mae.append(mean_absolute_error(y_test["target_{}".format(i)], y_predict))
    mse.append(mean_squared_error(y_test["target_{}".format(i)], y_predict))

print(f"R2 score {r2}")
print(f"Mean absoluate error {mae}")
print(f"Mean squared error {mse}")

#Visualize_
train_end_idx = int(num_samples * train_size)
test_time = data["time"][train_end_idx:].reset_index(drop=True)
train_time = data["time"][:train_end_idx].reset_index(drop=True)
test_co2 = data["co2"][train_end_idx:].reset_index(drop=True)
train_co2 = data["co2"][:train_end_idx].reset_index(drop=True)

# Create figure with 3 subplots for 3 models
fig, axes = plt.subplots(3, 1, figsize=(12, 10))
colors = ['#2E86AB', '#A23B72', '#F18F01']

for i in range(target_size):
    ax = axes[i]
    y_actual = y_test["target_{}".format(i)].reset_index(drop=True)

    ax.plot(train_time, train_co2, label='Training Data', color='gray', alpha=0.5, linewidth=1) # Plot training data
    ax.plot(test_time, y_actual, label='Actual', color='black', linewidth=2, alpha=0.7) # Plot actual test data
    ax.plot(test_time, y_predictions[i], label='Prediction', color=colors[i], linewidth=2, linestyle='--', alpha=0.8) # Plot prediction

    # Add metrics to title
    title = (f'Model {i+1} (target_{i}) - 'f'R2={r2[i]:.4f}, MAE={mae[i]:.2f}')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Time', fontsize=10)
    ax.set_ylabel('CO₂ (ppm)', fontsize=10)
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle('CO₂ Prediction - Comparison of 3 Models', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.show()
