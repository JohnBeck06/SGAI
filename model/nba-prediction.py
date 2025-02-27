import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# Load the player statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'
team_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\team_stats.csv'

player_data = pd.read_csv(player_file_path)
team_data = pd.read_csv(team_file_path)

# Standardize column names to match between datasets
team_data.rename(columns={'team': 'TEAM', 'year': 'YEAR'}, inplace=True)

# Handle 'DNP' and missing YEAR values
player_data = player_data.replace('DNP', np.nan)
player_data['YEAR'] = pd.to_numeric(player_data['YEAR'], errors='coerce')

# Convert relevant columns to numeric, handling non-numeric values
numeric_columns = ['PTS', 'USG_PCT', 'OFF_RTG', 'AST', 'TRB', 'TS_PCT', 'EFG_PCT']
player_data[numeric_columns] = player_data[numeric_columns].apply(pd.to_numeric, errors='coerce')

# Merge player and team data
merged_data = pd.merge(player_data, team_data, on=['TEAM', 'YEAR'], how='left')

# Drop rows with critical missing values
merged_data = merged_data.dropna(subset=numeric_columns)

# Calculate additional features
merged_data['Composite_Score'] = (0.6 * merged_data['PTS']) + (0.2 * merged_data['USG_PCT']) + (0.2 * merged_data['OFF_RTG'])
merged_data['AST_per_GAME'] = merged_data['AST'] / merged_data['GAME_NUMBER']
merged_data['TRB_per_GAME'] = merged_data['TRB'] / merged_data['GAME_NUMBER']

# Calculate rolling averages and EWMA for the last 20 and 5 games
merged_data['PTS_20_GAMES'] = merged_data['PTS'].rolling(window=20, min_periods=1).mean()
merged_data['PTS_5_GAMES'] = merged_data['PTS'].rolling(window=5, min_periods=1).mean()
merged_data['PTS_EWMA'] = merged_data['PTS'].ewm(span=10, adjust=False).mean()

# Fill missing values and handle infinities
fill_columns = ['PTS_20_GAMES', 'PTS_5_GAMES', 'PTS_EWMA', 'srs', 'pace', 'off_rtg', 'def_rtg']
merged_data[fill_columns] = merged_data[fill_columns].fillna(0)
merged_data[fill_columns] = merged_data[fill_columns].replace([np.inf, -np.inf], 0)

# Prepare input and output for the model
features = ['PTS_20_GAMES', 'PTS_5_GAMES', 'PTS_EWMA', 'srs', 'pace', 'off_rtg', 'def_rtg', 'AST_per_GAME', 'TRB_per_GAME']
target = 'PTS'

X = merged_data[features]
y = merged_data[target]

# Standardize the input features
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=features)

# Split into training and testing data with TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)

# Use the best model (RandomForest) with increased estimators and depth for accuracy
best_model = RandomForestRegressor(random_state=42, n_estimators=2000, max_depth=50, min_samples_split=2, min_samples_leaf=1, max_features='sqrt')
best_model.fit(X, y)

# Predict points using the best model
predictions = best_model.predict(X)
merged_data['Predicted_PTS'] = predictions



# Display the last 5 actual and predicted points
print(merged_data[['PTS', 'Predicted_PTS']].tail())

# Calculate and display MAE, RMSE, and R² metrics
mae = mean_absolute_error(y, predictions)
rmse = np.sqrt(mean_squared_error(y, predictions))
r2 = r2_score(y, predictions)

print(f"Mean Absolute Error (MAE): {mae}")
print(f"Root Mean Squared Error (RMSE): {rmse}")
print(f"R² (R-squared): {r2}")
