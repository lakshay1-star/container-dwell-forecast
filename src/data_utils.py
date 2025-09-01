import pandas as pd
from pathlib import Path
from typing import Tuple

# Define base paths
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"

def load_data(path: Path = DATA_DIR / "container_timeseries.csv") -> pd.DataFrame:
    """
    Loads the time-series data from the specified path.

    Args:
        path (Path): The file path to the CSV data.

    Returns:
        A pandas DataFrame containing the loaded data with a datetime index.
    """
    try:
        df = pd.read_csv(path, parse_dates=['date'])
        df.set_index('date', inplace=True)
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"Error: The file at {path} was not found.")

def create_features(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Creates time-series features from the input DataFrame.

    Args:
        df (pd.DataFrame): The input DataFrame with a datetime index.
        target_col (str): The name of the target variable column.

    Returns:
        A tuple containing the feature matrix (X) and the target vector (y).
    """
    df_features = df.copy()
    
    # Create time-based features
    df_features['day_of_week'] = df_features.index.dayofweek
    df_features['month'] = df_features.index.month
    
    # Create lag features
    df_features['lag_1'] = df_features[target_col].shift(1)
    df_features['lag_7'] = df_features[target_col].shift(7)
    
    # Create rolling window features
    df_features['rolling_mean_7'] = df_features[target_col].shift(1).rolling(window=7).mean()
    df_features['rolling_std_7'] = df_features[target_col].shift(1).rolling(window=7).std()

    # Drop rows with NaN values created by lags/rolling windows
    df_features.dropna(inplace=True)
    
    # Define features and target
    features = [
        'arrival_volume', 'weather_flag', 'holiday_flag', 'special_event',
        'day_of_week', 'month', 'lag_1', 'lag_7', 'rolling_mean_7', 'rolling_std_7'
    ]
    X = df_features[features]
    y = df_features[target_col]
    
    return X, y