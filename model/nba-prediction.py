import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
import warnings

# Suppress warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Load the player and team statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'
team_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\team_stats.csv'

player_data = pd.read_csv(player_file_path)
team_data = pd.read_csv(team_file_path)

# Standardize column names to avoid KeyErrors
team_data.columns = team_data.columns.str.strip().str.upper()
player_data.columns = player_data.columns.str.strip().str.upper()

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

# Manual input for the next game's team and opponent statistics
print("\nEnter the stats for the next game:")
team_reb = float(input("Player's Team Rebounds per Game (TEAM_REB): "))
opp_reb = float(input("Opponent Rebounds per Game (OPP_REB): "))
opp_def_rtg = float(input("Opponent Defensive Rating (DEF_RTG): "))
opp_pace = float(input("Opponent Pace of Play (PACE): "))

# Add these as new columns to the player_data
player_data['TEAM_REB'] = team_reb
player_data['OPP_REB'] = opp_reb
player_data['OPP_DEF_RTG'] = opp_def_rtg
player_data['OPP_PACE'] = opp_pace

# Adding combined metrics (averages of both teams' metrics)
player_data['AVG_TRB'] = (player_data['TEAM_REB'] + player_data['OPP_REB']) / 2
player_data['AVG_DEF_RTG'] = (player_data['OFF_RTG'] + player_data['OPP_DEF_RTG']) / 2
player_data['AVG_PACE'] = (player_data['MINUTES_PLAYED'] + player_data['OPP_PACE']) / 2

# Prepare input and output for the model
features = [col for col in player_data.columns if col not in ['TRB', 'TEAM', 'YEAR', 'PLAYER_NAME']]
target = 'TRB'

X = player_data[features].select_dtypes(include=[np.number])
y = player_data[target].fillna(0)

# Scale and impute data
scaler = MinMaxScaler()
imputer = SimpleImputer(strategy='mean')

X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

# Model Training with GridSearchCV
tscv = TimeSeriesSplit(n_splits=5)
model = GradientBoostingRegressor(random_state=42)

grid_search = GridSearchCV(estimator=model, param_grid={
    'max_depth': [3, 4, 5],
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.05, 0.1, 0.2],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}, cv=tscv, scoring='neg_mean_absolute_error')

grid_search.fit(X, y)
best_model = grid_search.best_estimator_

# Initialize lists for evaluation metrics
y_preds, y_actuals = [], []

# Predict and evaluate the last 5 games
print("\nPredicted vs Actual Rebounds for the 5 Most Recent Games:")
for i in range(5, 0, -1):
    test_data = player_data.iloc[[-i]]
    X_test = test_data[features].select_dtypes(include=[np.number])
    y_actual = test_data[target].values[0]
    
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    
    y_pred = best_model.predict(X_test)[0]
    
    y_preds.append(y_pred)
    y_actuals.append(y_actual)
    
    print(f"Game {len(player_data) - i}: Predicted = {y_pred:.2f}, Actual = {y_actual}")

# Performance metrics
print("\nModel Performance on Last 5 Games:")
print(f"MAE: {mean_absolute_error(y_actuals, y_preds):.2f}")
print(f"RMSE: {(mean_squared_error(y_actuals, y_preds))**0.5:.2f}")
print(f"R²: {r2_score(y_actuals, y_preds):.2f}")

# Predict the next game
recent_games = player_data.iloc[-10:]
next_game_features = recent_games[features].select_dtypes(include=[np.number]).median().to_frame().T

next_game_features = pd.DataFrame(imputer.transform(next_game_features), columns=next_game_features.columns)
next_game_features_scaled = pd.DataFrame(scaler.transform(next_game_features), columns=next_game_features.columns)

next_game_prediction = max(1, best_model.predict(next_game_features_scaled)[0])
print(f'\nPrediction for Total Rebounds in the Next Game: {next_game_prediction:.2f}')
