import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

# Load the player and team statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'
team_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\team_stats.csv'

player_data = pd.read_csv(player_file_path)
team_data = pd.read_csv(team_file_path)

# Standardize column names to match between datasets
team_data.rename(columns={'team': 'TEAM', 'year': 'YEAR'}, inplace=True)

# Handle 'DNP' and missing YEAR values
player_data = player_data.replace('DNP', np.nan, regex=True)
player_data['YEAR'] = pd.to_numeric(player_data['YEAR'], errors='coerce')

# Convert 'MINUTES_PLAYED' from 'MM:SS' format to float
def convert_minutes_to_float(minutes_str):
    try:
        minutes, seconds = map(int, minutes_str.split(':'))
        return minutes + seconds / 60
    except (ValueError, AttributeError):
        return 0.0

player_data['MINUTES_PLAYED'] = player_data['MINUTES_PLAYED'].apply(convert_minutes_to_float)

# Convert relevant columns to numeric, handling non-numeric values
numeric_columns = ['PTS', 'AST', 'TRB', 'ORB', 'DRB', 'STL', 'BLK', 'TOV', 'PF', 'GAME_SCORE',
                   'FGA', 'FG3A', 'FTA', 'FGPCT', 'FG3PCT', 'FTPCT', 'TS_PCT', 'EFG_PCT',
                   'ORB_PCT', 'DRB_PCT', 'TRB_PCT', 'AST_PCT', 'STL_PCT', 'BLK_PCT',
                   'TOV_PCT', 'USG_PCT', 'OFF_RTG', 'DEF_RTG', 'GMSC', 'BPM', 'MINUTES_PLAYED', 'GAME_NUMBER']
player_data[numeric_columns] = player_data[numeric_columns].apply(pd.to_numeric, errors='coerce')

# Merge player and team data
merged_data = pd.merge(player_data, team_data, on=['TEAM', 'YEAR'], how='left')

# Fill missing values with 0 to avoid data loss
merged_data[numeric_columns] = merged_data[numeric_columns].fillna(0)

# One-Hot Encode categorical columns
merged_data = pd.get_dummies(merged_data, columns=['TEAM', 'OPP_TEAM', 'GAME_LOCATIONS'], drop_first=True)

# Feature engineering
merged_data['Composite_Score'] = (0.6 * merged_data['PTS']) + (0.2 * merged_data['USG_PCT']) + (0.2 * merged_data['OFF_RTG'])
merged_data['AST_per_GAME'] = merged_data['AST'] / (merged_data['GAME_NUMBER'] + 1)
merged_data['TRB_per_GAME'] = merged_data['TRB'] / (merged_data['GAME_NUMBER'] + 1)
merged_data['MIN_per_GAME'] = merged_data['MINUTES_PLAYED'] / (merged_data['GAME_NUMBER'] + 1)
merged_data['Shooting_Efficiency'] = (merged_data['FGPCT'] + merged_data['FG3PCT'] + merged_data['FTPCT']) / 3

# Calculate rolling averages and EWMA for key statistics
rolling_features = ['PTS', 'AST', 'TRB', 'GAME_SCORE', 'MINUTES_PLAYED']
for feature in rolling_features:
    merged_data[f'{feature}_20_GAMES'] = merged_data[feature].rolling(window=20, min_periods=1).mean()
    merged_data[f'{feature}_5_GAMES'] = merged_data[feature].rolling(window=5, min_periods=1).mean()
    merged_data[f'{feature}_EWMA'] = merged_data[feature].ewm(span=10, adjust=False).mean()

# Fill remaining missing values and handle infinities
merged_data = merged_data.fillna(0)
merged_data = merged_data.replace([np.inf, -np.inf], 0)

# Prepare input and output for the model
features = [col for col in merged_data.columns if col not in ['PTS', 'PLAYERNAME', 'GAME_DATE']]
target = 'PTS'

X = merged_data[features]
y = merged_data[target]

# Check for empty dataset scenario
if X.shape[0] == 0:
    print("No valid data available for training. Please check data preprocessing steps.")
else:
    # Standardize the input features
    scaler = StandardScaler()
    X = pd.DataFrame(scaler.fit_transform(X), columns=features)

    # Split into training and testing data with TimeSeriesSplit
    tscv = TimeSeriesSplit(n_splits=5)

    # Use a RandomForest model with optimized hyperparameters
    model = RandomForestRegressor(
        random_state=42,
        n_estimators=3000,
        max_depth=70,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features='sqrt'
    )
    model.fit(X, y)

    # Predict points using the model
    predictions = model.predict(X)
    merged_data['Predicted_PTS'] = predictions

    # Display the last 5 actual and predicted points
    print(merged_data[['PTS', 'Predicted_PTS']].tail())