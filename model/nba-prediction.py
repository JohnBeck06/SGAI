import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings

# Suppress warnings to improve speed
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Load the player and team statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'

player_data = pd.read_csv(player_file_path)

# Standardize column names to match between datasets
team_data.rename(columns={'team': 'TEAM', 'year': 'YEAR'}, inplace=True)

# Handle 'DNP' and missing YEAR values
player_data = player_data.replace('DNP', np.nan)
player_data['YEAR'] = pd.to_numeric(player_data['YEAR'], errors='coerce')

# Convert relevant columns to numeric, handling non-numeric values
numeric_columns = ['USG_PCT', 'OFF_RTG', 'AST', 'TRB', 'TS_PCT', 'EFG_PCT', 'PTS']
player_data[numeric_columns] = player_data[numeric_columns].apply(pd.to_numeric, errors='coerce')

# Merge player and team data
merged_data = pd.merge(player_data, team_data, on=['TEAM', 'YEAR'], how='left')

# Drop rows with critical missing values
merged_data = merged_data.dropna(subset=numeric_columns)

# Calculate additional features without using 'PTS'
merged_data['Composite_Score'] = (0.6 * merged_data['USG_PCT']) + (0.4 * merged_data['OFF_RTG'])
merged_data['AST_per_GAME'] = merged_data['AST'] / merged_data['GAME_NUMBER']
merged_data['TRB_per_GAME'] = merged_data['TRB'] / merged_data['GAME_NUMBER']

# Calculate rolling averages and EWMA without using 'PTS'
merged_data['PTS_20_GAMES'] = merged_data['PTS'].shift(1).rolling(window=20, min_periods=1).mean()
merged_data['PTS_5_GAMES'] = merged_data['PTS'].shift(1).rolling(window=5, min_periods=1).mean()
merged_data['PTS_EWMA'] = merged_data['PTS'].shift(1).ewm(span=10, adjust=False).mean()

# Calculate rolling averages for team statistics
team_rolling_features = ['srs', 'pace', 'off_rtg', 'def_rtg']
for feature in team_rolling_features:
    merged_data[f'{feature}_20_GAMES'] = merged_data.groupby('TEAM')[feature].shift(1).rolling(window=20, min_periods=1).mean()
    merged_data[f'{feature}_5_GAMES'] = merged_data.groupby('TEAM')[feature].shift(1).rolling(window=5, min_periods=1).mean()
    

# Fill missing values and handle infinities
fill_columns = ['PTS_20_GAMES', 'PTS_5_GAMES', 'PTS_EWMA'] + [f'{f}_20_GAMES' for f in team_rolling_features] + [f'{f}_5_GAMES' for f in team_rolling_features]
merged_data[fill_columns] = merged_data[fill_columns].fillna(0)
merged_data[fill_columns] = merged_data[fill_columns].replace([np.inf, -np.inf], 0)

# Remove outlier
merged_data = merged_data[merged_data['PTS'] < 100]

# Prepare input and output for the model
features = ['PTS_20_GAMES', 'PTS_5_GAMES', 'PTS_EWMA', 'srs_20_GAMES', 'pace_20_GAMES', 'off_rtg_20_GAMES', 'def_rtg_20_GAMES', 'AST_per_GAME', 'TRB_per_GAME']
target = 'PTS'

X = merged_data[features]
y = merged_data[target]

# Standardize the input features
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=features)

# Hyperparameter tuning with GridSearchCV
tscv = TimeSeriesSplit(n_splits=5)
model = GradientBoostingRegressor(random_state=42)
param_grid = {
    'n_estimators': [500, 1000],
    'max_depth': [20, 50],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'learning_rate': [0.01, 0.1]
}

grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=tscv, n_jobs=-1, scoring='neg_mean_squared_error')
grid_search.fit(X, y)
best_model = grid_search.best_estimator_

# Sequential prediction to avoid data leakage
predicted_points = [np.nan] * 20

for i in range(20, len(X)):
    best_model.fit(X[:i], y[:i])
    predicted_points.append(best_model.predict([X.iloc[i]])[0])

merged_data['Predicted_PTS'] = predicted_points

# Display the last 5 actual and predicted points
print(merged_data[['PTS', 'Predicted_PTS']].tail())

# Calculate and display MAE, RMSE, and R² metrics (ignoring initial NaN values)
valid_indices = ~np.isnan(predicted_points)
mae = mean_absolute_error(y[valid_indices], np.array(predicted_points)[valid_indices])
rmse = np.sqrt(mean_squared_error(y[valid_indices], np.array(predicted_points)[valid_indices]))
r2 = r2_score(y[valid_indices], np.array(predicted_points)[valid_indices])

print(f'Mean Absolute Error (MAE): {mae}')
print(f'Root Mean Squared Error (RMSE): {rmse}')
print(f'R² (R-squared): {r2}')
