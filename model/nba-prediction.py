import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Load the player statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'
player_data = pd.read_csv(player_file_path)

# Handle 'DNP' and missing YEAR values
player_data = player_data.replace('DNP', np.nan)
player_data['YEAR'] = pd.to_numeric(player_data['YEAR'], errors='coerce')

# Convert relevant columns to numeric, handling non-numeric values
numeric_columns = ['USG_PCT', 'OFF_RTG', 'AST', 'TRB', 'TS_PCT', 'EFG_PCT', 'PTS', 'ORB', 'DRB', 'TRB_PCT']
player_data[numeric_columns] = player_data[numeric_columns].apply(pd.to_numeric, errors='coerce')

# Convert 'MINUTES_PLAYED' from 'MM:SS' format to total minutes as a float
def convert_minutes_played(minutes_str):
    if isinstance(minutes_str, str) and ':' in minutes_str:
        minutes, seconds = minutes_str.split(':')
        return int(minutes) + int(seconds) / 60
    return 0

player_data['MINUTES_PLAYED'] = player_data['MINUTES_PLAYED'].apply(convert_minutes_played)
player_data['MINUTES_PLAYED'] = pd.to_numeric(player_data['MINUTES_PLAYED'], errors='coerce').fillna(0)

# Drop rows with critical missing values
player_data = player_data.dropna(subset=numeric_columns)

# Feature engineering: Adding advanced metrics
player_data['Composite_Score'] = (
    (0.4 * player_data['ORB']) +
    (0.4 * player_data['DRB']) +
    (0.1 * player_data['TRB_PCT']) +
    (0.1 * player_data['MINUTES_PLAYED'])
)
player_data['EFF'] = player_data['PTS'] + (0.7 * player_data['TRB']) + (0.5 * player_data['AST'])

# Adding rolling averages and medians for recent performance
player_data['TRB_Rolling_Mean_5'] = player_data['TRB'].rolling(window=5, min_periods=1).mean()
player_data['TRB_Rolling_Median_5'] = player_data['TRB'].rolling(window=5, min_periods=1).median()
player_data['Composite_Rolling_Mean_5'] = player_data['Composite_Score'].rolling(window=5, min_periods=1).mean()

# Prepare input and output for the model
features = [col for col in player_data.columns if col not in ['TRB', 'TEAM', 'YEAR', 'PLAYER_NAME']]
target = 'TRB'

# Ensure only numeric data is used
X = player_data[features].select_dtypes(include=[np.number])
y = player_data[target].fillna(0)

# Use MinMaxScaler to keep feature values in the 0 to 1 range
scaler = MinMaxScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Impute missing values with the mean of the column
imputer = SimpleImputer(strategy='mean')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# TimeSeriesSplit to prevent data leakage
tscv = TimeSeriesSplit(n_splits=5)

# Hyperparameter tuning with GridSearchCV
param_grid = {
    'max_depth': [3, 4, 5],
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.05, 0.1, 0.2],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

model = GradientBoostingRegressor(random_state=42)
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=tscv, scoring='neg_mean_absolute_error')
grid_search.fit(X, y)

# Best model from hyperparameter tuning
best_model = grid_search.best_estimator_

# Fit and predict for the 5 most recent games
print("\nPredicted vs Actual Rebounds for the 5 Most Recent Games:")
for i in range(5, 0, -1):
    train_data = player_data.iloc[:-i]
    test_data = player_data.iloc[[-i]]
    
    X_train = train_data[features].select_dtypes(include=[np.number])
    y_train = train_data[target]
    
    X_test = test_data[features].select_dtypes(include=[np.number])
    y_actual = test_data[target].values[0]
    
    # Check if X_test is not empty
    if X_test.empty:
        print(f"Game {len(player_data) - i}: Skipped due to empty test features.")
        continue
    
    # Align columns
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    
    # Impute and scale
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)
    
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    # Fit and predict
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)[0]
    
    print(f"Game {len(player_data) - i}: Predicted = {y_pred:.2f}, Actual = {y_actual}")

# Make the prediction for the next game using median instead of mean
recent_games = player_data.iloc[-10:]
next_game_features = recent_games[features].select_dtypes(include=[np.number]).median().to_frame().T

# Impute and scale the next game features
next_game_features = pd.DataFrame(imputer.transform(next_game_features), columns=next_game_features.columns)
next_game_features_scaled = pd.DataFrame(scaler.transform(next_game_features), columns=next_game_features.columns)

# Make the prediction for total rebounds with a minimum threshold of 1
next_game_prediction = max(1, best_model.predict(next_game_features_scaled)[0])
print(f'\nPrediction for Total Rebounds in the Next Game: {next_game_prediction}')
