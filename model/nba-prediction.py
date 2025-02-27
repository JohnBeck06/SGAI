import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

# Load the player statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'
team_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\team_stats.csv'

player_data = pd.read_csv(player_file_path)
team_data = pd.read_csv(team_file_path)

# Standardize column names to match between datasets
team_data.rename(columns={'team': 'TEAM', 'year': 'YEAR'}, inplace=True)

# Merge player and team data
merged_data = pd.merge(player_data, team_data, on=['TEAM', 'YEAR'], how='left')

# Convert relevant columns to numeric, handling non-numeric values
numeric_columns = ['PTS', 'USG_PCT', 'OFF_RTG']
merged_data[numeric_columns] = merged_data[numeric_columns].apply(pd.to_numeric, errors='coerce')
merged_data = merged_data.dropna(subset=numeric_columns)

# Calculate the composite score
merged_data['Composite_Score'] = (0.6 * merged_data['PTS']) + (0.2 * merged_data['USG_PCT']) + (0.2 * merged_data['OFF_RTG'])

# Filter data within one standard deviation
mean_composite = merged_data['Composite_Score'].mean()
std_composite = merged_data['Composite_Score'].std()
filtered_data = merged_data[(merged_data['Composite_Score'] >= mean_composite - std_composite) &
                            (merged_data['Composite_Score'] <= mean_composite + std_composite)].copy()

# Calculate rolling averages for the last 20 and 5 games
filtered_data['PTS_20_GAMES'] = filtered_data['PTS'].rolling(window=20, min_periods=1).mean()
filtered_data['PTS_5_GAMES'] = filtered_data['PTS'].rolling(window=5, min_periods=1).mean()

# Fill missing values and handle infinities
fill_columns = ['PTS_20_GAMES', 'PTS_5_GAMES', 'srs', 'pace', 'off_rtg', 'def_rtg']
filtered_data[fill_columns] = filtered_data[fill_columns].fillna(0)
filtered_data[fill_columns] = filtered_data[fill_columns].replace([np.inf, -np.inf], 0)

# Prepare input and output for the model
features = ['PTS_20_GAMES', 'PTS_5_GAMES', 'srs', 'pace', 'off_rtg', 'def_rtg']
target = 'PTS'

X = filtered_data[features]
y = filtered_data[target]

# Standardize the input features
scaler = StandardScaler()
X = pd.DataFrame(scaler.fit_transform(X), columns=features)

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

# Model training using RandomForestRegressor with hyperparameter tuning
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 7, 10],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

model = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

# Make predictions
predictions = best_model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# Display evaluation metrics and predictions
print('MAE:', mae)
print('RMSE:', rmse)
print('R^2:', r2)
print('Predicted Points (PTS):', predictions[:5])
print('Actual Points (PTS):', y_test.values[:5])
