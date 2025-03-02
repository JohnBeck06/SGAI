import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Load the player statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'
player_data = pd.read_csv(player_file_path)

# Handle 'DNP' and missing YEAR values
player_data = player_data.replace('DNP', np.nan)
player_data['YEAR'] = pd.to_numeric(player_data['YEAR'], errors='coerce')

# Convert relevant columns to numeric
numeric_columns = ['USG_PCT', 'OFF_RTG', 'AST', 'TRB', 'TS_PCT', 'EFG_PCT', 'PTS', 'ORB', 'DRB', 'TRB_PCT']
player_data[numeric_columns] = player_data[numeric_columns].apply(pd.to_numeric, errors='coerce')

# Convert 'MINUTES_PLAYED' from 'MM:SS' format to total minutes
def convert_minutes_played(minutes_str):
    if isinstance(minutes_str, str) and ':' in minutes_str:
        minutes, seconds = minutes_str.split(':')
        return int(minutes) + int(seconds) / 60
    return 0

player_data['MINUTES_PLAYED'] = player_data['MINUTES_PLAYED'].apply(convert_minutes_played)
player_data['MINUTES_PLAYED'] = pd.to_numeric(player_data['MINUTES_PLAYED'], errors='coerce').fillna(0)

# Drop rows with critical missing values
player_data = player_data.dropna(subset=numeric_columns)

# Feature engineering
player_data['Composite_Score'] = (
    (0.4 * player_data['ORB']) + (0.4 * player_data['DRB']) + (0.1 * player_data['TRB_PCT']) + (0.1 * player_data['MINUTES_PLAYED'])
)
player_data['EFF'] = player_data['PTS'] + (0.7 * player_data['TRB']) + (0.5 * player_data['AST'])

# Rolling averages
player_data['TRB_Rolling_Mean_5'] = player_data['TRB'].rolling(window=5, min_periods=1).mean()
player_data['Composite_Rolling_Mean_5'] = player_data['Composite_Score'].rolling(window=5, min_periods=1).mean()

TOTAL_REBOUNDS_GAME = 90  # Example value, adjust as needed

# Include TRB% in features
features = ['USG_PCT', 'OFF_RTG', 'AST', 'TS_PCT', 'EFG_PCT', 'PTS', 'ORB', 'DRB', 'TRB_PCT',
            'Composite_Score', 'EFF', 'TRB_Rolling_Mean_5', 'Composite_Rolling_Mean_5', 'MINUTES_PLAYED']

target = 'TRB'

# Ensure only numeric data is used
X = player_data[features].select_dtypes(include=[np.number])
y = player_data[target].fillna(0)

# Scale and impute data
scaler = MinMaxScaler()
imputer = SimpleImputer(strategy='mean')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)

# Hyperparameter tuning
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
best_model = grid_search.best_estimator_

# Predict last 5 games
print("\nPredicted vs Actual Rebounds for the 5 Most Recent Games:")
for i in range(5, 0, -1):
    train_data = player_data.iloc[:-i]
    test_data = player_data.iloc[[-i]]
    
    X_train = train_data[features].select_dtypes(include=[np.number])
    y_train = train_data[target]
    
    X_test = test_data[features].select_dtypes(include=[np.number])
    y_actual = test_data[target].values[0]
    
    if X_test.empty:
        print(f"Game {len(player_data) - i}: Skipped due to empty test features.")
        continue
    
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)
    X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)[0]
    
    print(f"Game {len(player_data) - i}: Predicted = {y_pred:.2f}, Actual = {y_actual}")

# Train final model on all past data
best_model.fit(X, y)

# Use the most recent 10 games to predict the next one
recent_games = player_data.iloc[-10:]
next_game_features = recent_games[features].select_dtypes(include=[np.number]).median().to_frame().T

# Impute and scale the next game features
next_game_features = pd.DataFrame(imputer.transform(next_game_features), columns=next_game_features.columns)
next_game_features_scaled = pd.DataFrame(scaler.transform(next_game_features), columns=next_game_features.columns)

# Make final prediction for total rebounds in the next game
next_game_prediction = max(1, best_model.predict(next_game_features_scaled)[0])

print(f'\nFinal Prediction for Total Rebounds in the Next Game: {next_game_prediction}')
