import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

DATASET = "results/traffic_dataset.csv"
MODEL_PATH = "models/traffic_queue_model.pkl"

FEATURES = [
    "time_seconds",
    "phase",
    "north_queue",
    "south_queue",
    "east_queue",
    "west_queue",
    "total_queue",
    "vehicles_in_network",
    "average_waiting_seconds"
]

TARGET = "next_step_queue"


def main():
    os.makedirs("models", exist_ok=True)

    data = pd.read_csv(DATASET)

    # Keep different simulation seeds separated between
    # training and testing to reduce data leakage.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(data, groups=data["seed"])
    )

    train = data.iloc[train_idx]
    test = data.iloc[test_idx]

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_test = test[FEATURES]
    y_test = test[TARGET]

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    print("Training Random Forest model...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\n=== MODEL EVALUATION ===")
    print("Training records:", len(train))
    print("Testing records:", len(test))
    print("Test seeds:", sorted(test["seed"].unique()))
    print(f"Mean Absolute Error (MAE): {mae:.3f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.3f}")
    print(f"R² score: {r2:.3f}")

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "target": TARGET
        },
        MODEL_PATH
    )

    print("\nModel saved to:", MODEL_PATH)

    print("\nSample predictions:")
    for actual, predicted in zip(y_test.iloc[:10], predictions[:10]):
        print(f"Actual queue: {actual:5.1f} | Predicted: {predicted:5.2f}")


if __name__ == "__main__":
    main()