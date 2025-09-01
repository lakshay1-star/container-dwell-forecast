import json
import joblib
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from data_utils import load_data, create_features

# Define base paths
BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def run_pipeline():
    """
    Executes the full machine learning pipeline for the time-series forecast.
    """
    print("Starting the forecasting pipeline...")

    # 1. Load data
    raw_df = load_data()
    print("Data loaded successfully.")

    # 2. Create features
    X, y = create_features(raw_df, target_col='avg_dwell_days')
    print("Features created successfully.")

    # 3. Split data (time-series split)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print("Data split into training and testing sets.")

    # 4. Train model
    model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("Model training complete.")

    # 5. Evaluate model
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse**0.5
    metrics = {'mse': mse, 'rmse': rmse}
    
    print(f"Evaluation complete. RMSE: {rmse:.4f}")

    # 6. Save artifacts
    joblib.dump(model, RESULTS_DIR / 'rf_dwell.joblib')
    with open(RESULTS_DIR / 'rf_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)

    # 7. Create and save evaluation plot
    plt.figure(figsize=(15, 7))
    plt.plot(y_test.index, y_test.values, label='Actual Dwell Time')
    plt.plot(y_test.index, predictions, label='Predicted Dwell Time', linestyle='--')
    plt.title('Container Dwell Time: Actual vs. Predicted')
    plt.xlabel('Date')
    plt.ylabel('Average Dwell Days')
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS_DIR / 'rf_vs_true.png')
    
    print(f"Pipeline finished. All artifacts saved to the '{RESULTS_DIR}' directory.")

if __name__ == "__main__":
    run_pipeline()