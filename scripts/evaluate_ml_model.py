import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATASET = "results/traffic_dataset.csv"
MODEL_PATH = "models/traffic_queue_model.pkl"

data = pd.read_csv(DATASET)

# Use the same unseen test seed as the training script.
test = data[data["seed"] == 123].copy()

saved = joblib.load(MODEL_PATH)
model = saved["model"]
features = saved["features"]
target = saved["target"]

X_test = test[features]
y_test = test[target]
predictions = model.predict(X_test)

test["predicted_queue"] = predictions
test["absolute_error"] = (
    test[target] - test["predicted_queue"]
).abs()

print("=== TEST-SET EVALUATION ===")
print("Test records:", len(test))
print("Actual average queue:", round(y_test.mean(), 3))
print("MAE:", round(mean_absolute_error(y_test, predictions), 3))
print(
    "RMSE:",
    round(mean_squared_error(y_test, predictions) ** 0.5, 3)
)
print("R²:", round(r2_score(y_test, predictions), 3))

print("\n=== PERFORMANCE BY ACTUAL QUEUE ===")

test["traffic_level"] = pd.cut(
    test[target],
    bins=[-1, 5, 10, 20, float("inf")],
    labels=["Low (0-5)", "Moderate (6-10)", "High (11-20)", "Very high (21+)"]
)

print(
    test.groupby("traffic_level", observed=False)
    .agg(
        records=("absolute_error", "size"),
        MAE=("absolute_error", "mean"),
        actual_average=(target, "mean"),
        predicted_average=("predicted_queue", "mean")
    )
    .round(3)
)

test.to_csv("results/ml_test_predictions.csv", index=False)
print("\nPredictions saved to results/ml_test_predictions.csv")