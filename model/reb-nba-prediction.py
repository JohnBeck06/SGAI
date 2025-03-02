import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from xgboost import XGBRegressor
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

# Load the player statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'
player_data = pd.read_csv(player_file_path)

# Handle 'DNP' and missing values correctly
player_data = player_data.replace('DNP', np.nan)
player_data['YEAR'] = pd.to_numeric(player_data['YEAR'], errors='coerce')

# Convert relevant columns to numeric
cols_to_convert = [
    'USG_PCT', 'OFF_RTG', 'AST', 'TRB', 'ORB', 'DRB', 'TS_PCT', 'EFG_PCT', 
    'PTS', 'TRB_PCT', 'ORB_PCT', 'DRB_PCT', 'STL', 'BLK', 'TOV', 'AST_PCT', 
    'STL_PCT', 'BLK_PCT', 'OPP_SRS', 'OPP_PACE', 'OPP_OFF_RTG', 'OPP_DEF_RTG'
]

for col in cols_to_convert:
    if col in player_data.columns:
        player_data[col] = pd.to_numeric(player_data[col], errors='coerce')

# Better minutes played conversion
def convert_minutes_played(minutes_str):
    if pd.isna(minutes_str) or minutes_str == 'DNP' or minutes_str == 0:
        return 0.0
    
    # Handle mm:ss format
    if isinstance(minutes_str, str) and ':' in minutes_str:
        try:
            minutes, seconds = minutes_str.split(':')
            return float(minutes) + float(seconds) / 60
        except ValueError:
            return 0.0
    
    # Handle already numeric values
    try:
        return float(minutes_str)
    except (ValueError, TypeError):
        return 0.0

player_data['MINUTES_PLAYED'] = player_data['MINUTES_PLAYED'].apply(convert_minutes_played)

# Handle missing values, but keep some rows that might be DNP for other reasons
player_data['ACTIVE'] = ~player_data['TRB'].isna()
player_data = player_data.dropna(subset=['GAME_NUMBER', 'GAME_DATE'], how='all')

# Fix date format for proper time series analysis
player_data['GAME_DATE'] = pd.to_datetime(player_data['GAME_DATE'], errors='coerce')
player_data = player_data.sort_values(by='GAME_DATE')

# ==========================================
# ENHANCED FEATURE ENGINEERING
# ==========================================

# Add game location flag (1 for home, 0 for away)
player_data['HOME_GAME'] = (player_data['GAME_LOCATIONS'] != '@').astype(int)

# Calculate days since last game (rest days)
player_data['DAYS_REST'] = player_data['GAME_DATE'].diff().dt.days.fillna(3)  # Default 3 days for first game
player_data.loc[player_data['DAYS_REST'] > 10, 'DAYS_REST'] = 10  # Cap at 10 days

# Flag for back-to-back games
player_data['BACK_TO_BACK'] = (player_data['DAYS_REST'] == 1).astype(int)

# Create comprehensive composite rebounding score
player_data['REBOUND_SCORE'] = (
    (0.4 * player_data['ORB']) + 
    (0.4 * player_data['DRB']) + 
    (0.1 * player_data['TRB_PCT']) + 
    (0.1 * player_data['MINUTES_PLAYED'])
)

# Overall player efficiency metrics
player_data['EFF'] = (
    player_data['PTS'] + 
    (0.7 * player_data['TRB']) + 
    (0.5 * player_data['AST']) + 
    (0.5 * player_data['STL']) + 
    (0.5 * player_data['BLK']) - 
    (0.5 * player_data['TOV'])
)

# Create rolling averages with different windows
for window in [3, 5, 10]:
    player_data[f'TRB_ROLLING_{window}'] = player_data['TRB'].rolling(window=window, min_periods=1).mean()
    player_data[f'ORB_ROLLING_{window}'] = player_data['ORB'].rolling(window=window, min_periods=1).mean()
    player_data[f'DRB_ROLLING_{window}'] = player_data['DRB'].rolling(window=window, min_periods=1).mean()
    player_data[f'REBOUND_SCORE_ROLLING_{window}'] = player_data['REBOUND_SCORE'].rolling(window=window, min_periods=1).mean()
    player_data[f'MINUTES_ROLLING_{window}'] = player_data['MINUTES_PLAYED'].rolling(window=window, min_periods=1).mean()
    
    # Rolling standard deviations to capture volatility
    player_data[f'TRB_STD_{window}'] = player_data['TRB'].rolling(window=window, min_periods=2).std().fillna(0)

# Exponentially weighted moving averages (recent games weighted more heavily)
player_data['TRB_EWM'] = player_data['TRB'].ewm(span=5, min_periods=1).mean()
player_data['MINUTES_EWM'] = player_data['MINUTES_PLAYED'].ewm(span=5, min_periods=1).mean()

# Rebounding rate per minute
player_data['REB_PER_MIN'] = player_data['TRB'] / player_data['MINUTES_PLAYED'].replace(0, 1)
player_data['REB_PER_MIN_ROLLING_5'] = player_data['REB_PER_MIN'].rolling(window=5, min_periods=1).mean()

# Matchup features - team specific adjustments
# Create opponent strength indicators
try:
    matchup_avg_rebounds = player_data.groupby('OPP_TEAM')['TRB'].mean().to_dict()
    player_data['OPP_REBOUND_DIFFICULTY'] = player_data['OPP_TEAM'].map(matchup_avg_rebounds).fillna(player_data['TRB'].mean())
except:
    print("Warning: OPP_TEAM data might be missing. Skipping matchup features.")

# Trend features - is player's rebounding trending up or down?
player_data['TRB_TREND'] = player_data['TRB_ROLLING_5'] - player_data['TRB_ROLLING_10']

# Game context features
player_data['HIGH_USAGE_GAME'] = (player_data['USG_PCT'] > player_data['USG_PCT'].mean() + player_data['USG_PCT'].std()).astype(int)

# Create interactions between key features
player_data['MINUTES_X_TRB_PCT'] = player_data['MINUTES_PLAYED'] * player_data['TRB_PCT']
player_data['MINUTES_X_ORB_PCT'] = player_data['MINUTES_PLAYED'] * player_data['ORB_PCT']
player_data['MINUTES_X_DRB_PCT'] = player_data['MINUTES_PLAYED'] * player_data['DRB_PCT']

# Game pace adjustment
player_data['PACE_ADJUSTMENT'] = player_data['OPP_PACE'] / player_data['OPP_PACE'].mean()
player_data['EXPECTED_REBOUNDS'] = player_data['TRB_ROLLING_5'] * player_data['PACE_ADJUSTMENT']

# Clean up any infinities or NaNs
player_data = player_data.replace([np.inf, -np.inf], np.nan)

# Filter active games for model training
active_games = player_data[player_data['ACTIVE']].copy()

# ==========================================
# FEATURE SELECTION AND MODEL TRAINING
# ==========================================

# Define features with our new engineered features
features = [
    # Basic stats
    'MINUTES_PLAYED', 'USG_PCT', 'ORB_PCT', 'DRB_PCT', 'TRB_PCT',
    
    # Rolling averages
    'TRB_ROLLING_3', 'TRB_ROLLING_5', 'TRB_ROLLING_10', 
    'ORB_ROLLING_5', 'DRB_ROLLING_5',
    'REBOUND_SCORE_ROLLING_5', 'MINUTES_ROLLING_5',
    
    # Variability metrics
    'TRB_STD_5', 
    
    # Weighted averages
    'TRB_EWM', 'MINUTES_EWM',
    
    # Efficiency metrics
    'REB_PER_MIN', 'REB_PER_MIN_ROLLING_5',
    
    # Game context
    'HOME_GAME', 'DAYS_REST', 'BACK_TO_BACK',
    
    # Trend indicators
    'TRB_TREND',
    
    # Interactions
    'MINUTES_X_TRB_PCT', 'MINUTES_X_ORB_PCT', 'MINUTES_X_DRB_PCT',
    'EXPECTED_REBOUNDS',
    
    # Additional context
    'HIGH_USAGE_GAME'
]

# Add 'OPP_REBOUND_DIFFICULTY' and 'PACE_ADJUSTMENT' if they exist
if 'OPP_REBOUND_DIFFICULTY' in active_games.columns:
    if 'OPP_REBOUND_DIFFICULTY' not in features:
        features.append('OPP_REBOUND_DIFFICULTY')
if 'PACE_ADJUSTMENT' in active_games.columns:
    if 'PACE_ADJUSTMENT' not in features:
        features.append('PACE_ADJUSTMENT')

# Add any features from original model that aren't in our new list
original_features = [
    'USG_PCT', 'OFF_RTG', 'AST', 'TS_PCT', 'EFG_PCT', 'PTS', 'ORB', 'DRB', 'TRB_PCT',
    'REBOUND_SCORE', 'EFF', 'MINUTES_PLAYED'
]

for feat in original_features:
    if feat not in features and feat in active_games.columns:
        features.append(feat)

# Ensure all features exist in the dataframe
features = [f for f in features if f in active_games.columns]

target = 'TRB'

# Prepare data for modeling
X = active_games[features].select_dtypes(include=[np.number])
y = active_games[target]

# First handle missing values
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Scale features
scaler = RobustScaler()  # More robust to outliers than MinMaxScaler
X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns)

# Time series cross-validation
tscv = TimeSeriesSplit(n_splits=5)

# Set up an ensemble of models
models = {
    'gradient_boosting': GradientBoostingRegressor(random_state=42),
    'random_forest': RandomForestRegressor(random_state=42),
    'elastic_net': ElasticNet(random_state=42, max_iter=5000),  # Increased max_iter to address convergence warnings
    'xgboost': XGBRegressor(random_state=42, objective='reg:squarederror')
}

# Hyperparameter grids for each model
param_grids = {
    'gradient_boosting': {
        'max_depth': [3, 4, 5],
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.05, 0.1, 0.2],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'subsample': [0.8, 0.9, 1.0]
    },
    'random_forest': {
        'max_depth': [5, 8, 10],
        'n_estimators': [100, 200],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 'log2']
    },
    'elastic_net': {
        'alpha': [0.001, 0.01, 0.1, 1.0],
        'l1_ratio': [0.1, 0.5, 0.7, 0.9]
    },
    'xgboost': {
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1, 0.2],
        'n_estimators': [100, 200],
        'gamma': [0, 0.1, 0.2],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
}

# Train each model with hyperparameter tuning
best_models = {}
model_scores = {}

for name, model in models.items():
    print(f"Training {name}...")
    
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grids[name],
        cv=tscv,
        scoring='neg_mean_absolute_error',
        n_jobs=-1 if name != 'xgboost' else 1  # Avoid parallel issues with XGBoost
    )
    
    grid_search.fit(X_scaled, y)
    best_models[name] = grid_search.best_estimator_
    model_scores[name] = -grid_search.best_score_  # Convert back to positive MAE
    
    print(f"{name} best parameters: {grid_search.best_params_}")
    print(f"{name} MAE: {-grid_search.best_score_:.4f}")

# Select the best performing model
best_model_name = min(model_scores, key=model_scores.get)
best_model = best_models[best_model_name]
print(f"\nBest model: {best_model_name} with MAE: {model_scores[best_model_name]:.4f}")

# Get feature importances from tree-based models
if best_model_name in ['gradient_boosting', 'random_forest', 'xgboost']:
    if best_model_name == 'xgboost':
        importances = best_model.feature_importances_
    else:
        importances = best_model.feature_importances_
    
    feature_importance = pd.DataFrame({
        'Feature': X_scaled.columns,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    print("\nTop 10 feature importances:")
    print(feature_importance.head(10))

# ==========================================
# MODEL EVALUATION ON KNOWN GAMES
# ==========================================

def evaluate_recent_games(n_games=10):
    recent_errors = []
    predictions = []
    actuals = []
    
    # Only look at the last n actual games, not including missing/DNP games
    last_n_games = active_games.tail(n_games)
    
    for i in range(len(last_n_games)):
        try:
            train_data = active_games.iloc[:-n_games+i]
            test_game = last_n_games.iloc[i:i+1]
            
            if train_data.empty or test_game.empty:
                continue
                
            X_train = train_data[features].select_dtypes(include=[np.number])
            y_train = train_data[target]
            
            X_test = test_game[features].select_dtypes(include=[np.number])
            
            # Check if there is a valid target value
            if test_game[target].isna().all():
                continue
                
            y_actual = test_game[target].iloc[0]
                
            # Ensure columns match
            X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
            
            # Process the data
            X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
            X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)
            
            X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_imp), columns=X_train_imp.columns)
            X_test_scaled = pd.DataFrame(scaler.transform(X_test_imp), columns=X_test_imp.columns)
            
            # Train and predict
            best_model.fit(X_train_scaled, y_train)
            y_pred = best_model.predict(X_test_scaled)[0]
            
            # Round prediction to nearest 0.5 (more realistic for rebounds)
            y_pred_rounded = round(y_pred * 2) / 2
            
            error = abs(y_pred_rounded - y_actual)
            recent_errors.append(error)
            predictions.append(y_pred_rounded)
            actuals.append(y_actual)
            
            # Format game information for display
            game_info = test_game.iloc[0]
            opponent = game_info.get('OPP_TEAM', 'Unknown')
            game_date = game_info.get('GAME_DATE', 'Unknown')
            if isinstance(game_date, pd.Timestamp):
                game_date = game_date.strftime('%Y-%m-%d')
            minutes = game_info.get('MINUTES_PLAYED', 0)
            
            print(f"Game {game_date} vs {opponent} (played {minutes:.1f} mins): Predicted = {y_pred_rounded:.1f}, Actual = {y_actual} (Error: {error:.1f})")
        except Exception as e:
            print(f"Error evaluating game: {str(e)}")
    
    if recent_errors:
        avg_error = sum(recent_errors) / len(recent_errors)
        print(f"\nAverage error for last {len(recent_errors)} games: {avg_error:.2f}")
        
        mse = mean_squared_error(actuals, predictions)
        mae = mean_absolute_error(actuals, predictions)
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"Mean Absolute Error: {mae:.2f}")
    
    return predictions, actuals

# Evaluate on recent known games
print("\nEvaluating on recent games:")
try:
    recent_predictions, recent_actuals = evaluate_recent_games(10)
except Exception as e:
    print(f"Error during evaluation: {str(e)}")
    recent_predictions, recent_actuals = [], []

# ==========================================
# PREDICT NEXT GAME
# ==========================================

def predict_next_game(opponent=None, is_home=None, days_rest=None, minutes=None):
    # Train model on all available data
    best_model.fit(X_scaled, y)
    
    # Use the most recent 10 active games as a base
    recent_games = active_games.tail(10).copy()
    
    if recent_games.empty:
        print("Error: Not enough recent games data to make prediction.")
        return None, None, None
        
    # Create a new row for the prediction based on the most recent game
    next_game = recent_games.iloc[-1:].copy()
    
    # Update with any provided information
    if opponent is not None:
        next_game['OPP_TEAM'] = opponent
        
        # Update opponent difficulty if we have data for this team
        if 'OPP_REBOUND_DIFFICULTY' in next_game.columns and opponent in matchup_avg_rebounds:
            next_game['OPP_REBOUND_DIFFICULTY'] = matchup_avg_rebounds[opponent]
    
    if is_home is not None:
        next_game['HOME_GAME'] = 1 if is_home else 0
    
    if days_rest is not None:
        next_game['DAYS_REST'] = min(days_rest, 10)  # Cap at 10 days
        next_game['BACK_TO_BACK'] = 1 if days_rest == 1 else 0
    
    if minutes is not None:
        next_game['MINUTES_PLAYED'] = minutes
    
    # Update rolling averages and other time-dependent features
    last_n_trb = recent_games['TRB'].values
    
    next_game['TRB_ROLLING_3'] = np.mean(last_n_trb[-3:])
    next_game['TRB_ROLLING_5'] = np.mean(last_n_trb[-5:])
    next_game['TRB_ROLLING_10'] = np.mean(last_n_trb[-10:])
    next_game['TRB_STD_5'] = np.std(last_n_trb[-5:]) if len(last_n_trb) >= 5 else 0
    
    # Calculate expected minutes based on recent games if not specified
    if minutes is None:
        next_game['MINUTES_PLAYED'] = recent_games['MINUTES_PLAYED'].mean()
    
    next_game['MINUTES_ROLLING_5'] = recent_games['MINUTES_PLAYED'].tail(5).mean()
    
    if 'MINUTES_EWM' in next_game.columns:
        next_game['MINUTES_EWM'] = recent_games['MINUTES_PLAYED'].ewm(span=5, min_periods=1).mean().iloc[-1]
    
    # Update ORB and DRB rolling averages
    if 'ORB_ROLLING_5' in next_game.columns and 'ORB' in recent_games.columns:
        next_game['ORB_ROLLING_5'] = recent_games['ORB'].tail(5).mean()
    
    if 'DRB_ROLLING_5' in next_game.columns and 'DRB' in recent_games.columns:
        next_game['DRB_ROLLING_5'] = recent_games['DRB'].tail(5).mean()
    
    # Update trend
    if 'TRB_TREND' in next_game.columns:
        next_game['TRB_TREND'] = next_game['TRB_ROLLING_5'] - next_game['TRB_ROLLING_10']
    
    # Update minutes interactions
    for col in ['TRB_PCT', 'ORB_PCT', 'DRB_PCT']:
        interaction_col = f'MINUTES_X_{col}'
        if col in next_game.columns and interaction_col in next_game.columns:
            next_game[interaction_col] = next_game['MINUTES_PLAYED'] * next_game[col]
    
    # Update expected rebounds
    if 'PACE_ADJUSTMENT' in next_game.columns and 'TRB_ROLLING_5' in next_game.columns:
        next_game['EXPECTED_REBOUNDS'] = next_game['TRB_ROLLING_5'] * next_game['PACE_ADJUSTMENT']
    
    # Prepare features for prediction
    X_next = next_game[features].select_dtypes(include=[np.number])
    
    # Ensure columns match training data
    X_next = X_next.reindex(columns=X.columns, fill_value=0)
    
    # Process with imputer and scaler
    X_next_imp = pd.DataFrame(imputer.transform(X_next), columns=X_next.columns)
    X_next_scaled = pd.DataFrame(scaler.transform(X_next_imp), columns=X_next_imp.columns)
    
    # Make prediction
    prediction = best_model.predict(X_next_scaled)[0]
    
    # Round to nearest 0.5 for rebounds
    prediction_rounded = round(prediction * 2) / 2
    
    # Calculate confidence interval based on recent prediction errors
    if recent_predictions and recent_actuals:
        errors = [abs(pred - actual) for pred, actual in zip(recent_predictions, recent_actuals)]
        error_margin = np.mean(errors) * 1.96  # 95% confidence
        lower_bound = max(0, prediction_rounded - error_margin)
        upper_bound = prediction_rounded + error_margin
        
        return prediction_rounded, lower_bound, upper_bound
    
    return prediction_rounded, None, None

# ==========================================
# GENERATE PREDICTION FOR NEXT GAME
# ==========================================

# Extract next game information if possible
next_opponent = None
is_home_game = None
rest_days = None
expected_minutes = None

# Try to infer the next opponent and other details if possible
# This information can be adjusted as needed

try:
    # You can set these values manually here or get them from inputs
    # For now, we'll use default values based on recent averages
    expected_minutes = active_games['MINUTES_PLAYED'].tail(5).mean()
    
    # Default to 2 days rest if unknown
    rest_days = 2
    
    # Default to home game
    is_home_game = True
    
    # Try to find most common recent opponent not played recently
    recent_opponents = set(active_games['OPP_TEAM'].tail(5).values)
    all_opponents = set(active_games['OPP_TEAM'].unique())
    possible_next = all_opponents - recent_opponents
    if possible_next:
        next_opponent = list(possible_next)[0]
except Exception as e:
    print(f"Error inferring next game details: {str(e)}")

# Make prediction with available information
print("\n=========================================")
print("FINAL PREDICTION FOR NEXT GAME")
print("=========================================")

next_pred, lower, upper = predict_next_game(
    opponent=next_opponent, 
    is_home=is_home_game, 
    days_rest=rest_days,
    minutes=expected_minutes
)

if next_pred is not None:
    print(f"Predicted rebounds: {next_pred:.1f}")
    
    details = []
    if next_opponent:
        details.append(f"vs {next_opponent}")
    if is_home_game is not None:
        details.append("at home" if is_home_game else "away")
    if rest_days:
        details.append(f"with {rest_days} days rest")
    if expected_minutes:
        details.append(f"playing ~{expected_minutes:.1f} minutes")
    
    if details:
        print(f"Game context: {', '.join(details)}")
    
    if lower is not None and upper is not None:
        print(f"95% Confidence Interval: {lower:.1f} - {upper:.1f}")
else:
    print("Unable to make prediction for next game with available data.")

# ==========================================
# TEAM-SPECIFIC ANALYSIS
# ==========================================

print("\n=========================================")
print("REBOUNDING PERFORMANCE BY OPPONENT")
print("=========================================")

try:
    if 'OPP_TEAM' in active_games.columns:
        team_performance = active_games.groupby('OPP_TEAM')['TRB'].agg(['mean', 'count']).sort_values('mean', ascending=False)
        
        print("\nTop 5 Teams (Best Rebounding Performance):")
        if len(team_performance) >= 5:
            top_teams = team_performance.head(5)
            for idx, (team, data) in enumerate(top_teams.iterrows(), 1):
                print(f"{idx}. {team}: {data['mean']:.2f} rebounds/game ({int(data['count'])} games)")
        
        print("\nBottom 5 Teams (Worst Rebounding Performance):")
        if len(team_performance) >= 5:
            bottom_teams = team_performance.tail(5)
            for idx, (team, data) in enumerate(bottom_teams.iterrows(), 1):
                print(f"{idx}. {team}: {data['mean']:.2f} rebounds/game ({int(data['count'])} games)")
                
        # If next opponent is in the data, show specific performance
        if next_opponent in team_performance.index:
            team_data = team_performance.loc[next_opponent]
            print(f"\nVs {next_opponent}: {team_data['mean']:.2f} rebounds/game in {int(team_data['count'])} previous matchups")
except Exception as e:
    print(f"Error analyzing team performance: {str(e)}")

# Print contextual factors affecting rebounds
print("\n=========================================")
print("KEY FACTORS AFFECTING REBOUNDING")
print("=========================================")

# Minutes impact
if 'MINUTES_PLAYED' in active_games.columns and 'TRB' in active_games.columns:
    minutes_corr = active_games[['MINUTES_PLAYED', 'TRB']].corr().iloc[0, 1]
    print(f"Minutes impact: {minutes_corr:.3f} correlation")
    
    minutes_bins = [0, 20, 25, 30, 35, 40, 100]
    minutes_labels = ['<20', '20-25', '25-30', '30-35', '35-40', '40+']
    
    active_games['MINUTES_BIN'] = pd.cut(active_games['MINUTES_PLAYED'], bins=minutes_bins, labels=minutes_labels)
    minutes_analysis = active_games.groupby('MINUTES_BIN')['TRB'].mean().dropna()
    
    print("\nRebounds by Minutes Played:")
    for minutes_range, avg_reb in minutes_analysis.items():
        print(f"  {minutes_range} mins: {avg_reb:.2f} rebounds")

# Home vs Away
if 'HOME_GAME' in active_games.columns:
    home_avg = active_games[active_games['HOME_GAME'] == 1]['TRB'].mean()
    away_avg = active_games[active_games['HOME_GAME'] == 0]['TRB'].mean()
    print(f"\nHome games: {home_avg:.2f} rebounds")
    print(f"Away games: {away_avg:.2f} rebounds")

# Rest days impact
if 'DAYS_REST' in active_games.columns:
    rest_analysis = active_games.groupby('DAYS_REST')['TRB'].mean().sort_index()
    
    print("\nRebounds by Rest Days:")
    for days, avg_reb in rest_analysis.items():
        days_label = "0 (back-to-back)" if days == 0 else f"{int(days)}"
        print(f"  {days_label} day(s) rest: {avg_reb:.2f} rebounds")

# Recent trend
recent_trb = active_games['TRB'].tail(10).tolist()
recent_avg = sum(recent_trb) / len(recent_trb) if recent_trb else 0
season_avg = active_games['TRB'].mean()

print(f"\nRecent trend: {recent_avg:.2f} rebounds/game (last 10 games)")
print(f"Season average: {season_avg:.2f} rebounds/game")

if abs(recent_avg - season_avg) > 1:
    trend = "UPWARD" if recent_avg > season_avg else "DOWNWARD"
    print(f"** {trend} TREND DETECTED: {abs(recent_avg - season_avg):.2f} rebounds/game difference from season average **")


# Set the next opponent's information (this is the REAL next game we want to predict)
next_opponent = "UNK"  # We don't know the specific team but have their stats
is_home_game = True    # Adjust based on actual game location
rest_days = 2          # Adjust based on actual days rest
expected_minutes = active_games['MINUTES_PLAYED'].tail(5).mean()

# Next opponent's team stats - using the actual stats provided
next_team_stats = {
    'srs': -3.89,       
    'pace': 98.9,      
    'ortg': 111.3,     
    'drtg': 115.2,      
    'net_rtg': -4.0  
}

print("\n=========================================")
print("PREDICTION FOR NEXT UNKNOWN GAME")
print("=========================================")
print("Team Stats:")
print(f"SRS: {next_team_stats['srs']}")
print(f"Pace: {next_team_stats['pace']}")
print(f"Off Rtg: {next_team_stats['ortg']}")
print(f"Def Rtg: {next_team_stats['drtg']}")
print(f"Net Rtg: {next_team_stats['net_rtg']}")

# Based on the stats, this is a below-average defensive team

# Get recent form
recent_avg = active_games['TRB'].tail(10).mean()
print(f"Player's recent form (last 10 games): {recent_avg:.1f} rebounds/game")

# Get similar games against teams with comparable defensive ratings
similar_def_teams_games = []
if 'OPP_DEF_RTG' in active_games.columns:
    # Find games against teams with similar defensive ratings (±2 points)
    similar_def_teams_games = active_games[
        (active_games['OPP_DEF_RTG'] > next_team_stats['drtg'] - 2) & 
        (active_games['OPP_DEF_RTG'] < next_team_stats['drtg'] + 2)
    ]
    
if len(similar_def_teams_games) > 0:
    similar_def_avg = similar_def_teams_games['TRB'].mean()
    print(f"Against similar defensive teams: {similar_def_avg:.1f} rebounds")
else:
    # If we don't have OPP_DEF_RTG data, use below average teams as proxy
    below_avg_teams = ['SAC', 'POR', 'WAS', 'UTA', 'DET', 'CHO', 'SAS']
    below_avg_games = active_games[active_games['OPP_TEAM'].isin(below_avg_teams)]
    if not below_avg_games.empty:
        below_avg_reb = below_avg_games['TRB'].mean()
        print(f"Against below-average teams: {below_avg_reb:.1f} rebounds")
        similar_def_avg = below_avg_reb
    else:
        similar_def_avg = recent_avg

# Get minutes-adjusted prediction
minutes_ratio = expected_minutes / active_games['MINUTES_PLAYED'].mean()
minutes_based_pred = active_games['TRB'].mean() * minutes_ratio
print(f"For ~{expected_minutes:.1f} minutes, expected rebounds: {minutes_based_pred:.1f}")

# Pace-adjusted prediction
# If the opponent plays at a pace that's different from average, adjust accordingly
avg_pace = active_games['OPP_PACE'].mean() if 'OPP_PACE' in active_games.columns else 100.0
pace_ratio = next_team_stats['pace'] / avg_pace
pace_adjusted_pred = recent_avg * pace_ratio
print(f"Pace-adjusted prediction: {pace_adjusted_pred:.1f} rebounds")

# Generate enhanced prediction using weighted ensemble
weights = {
    'recent_avg': 0.35,          # Recent 10-game average
    'similar_def': 0.30,         # Performance vs similar defensive teams
    'minutes_based': 0.20,       # Minutes-adjusted prediction
    'pace_adjusted': 0.15        # Pace-adjusted prediction
}

# Calculate weighted prediction
ensemble_pred = (
    weights['recent_avg'] * recent_avg +
    weights['similar_def'] * similar_def_avg +
    weights['minutes_based'] * minutes_based_pred +
    weights['pace_adjusted'] * pace_adjusted_pred
)

# Round to nearest 0.5
final_pred = round(ensemble_pred * 2) / 2

# Calculate confidence interval
confidence_margin = active_games['TRB'].std() * 1.5  # Use 1.5 std deviations
lower_bound = max(0, final_pred - confidence_margin)
upper_bound = final_pred + confidence_margin

print("\n=========================================")
print("FINAL PREDICTION FOR NEXT GAME")
print("=========================================")
print(f"Predicted rebounds: {final_pred}")
print(f"Game context: against below-average defensive team (home), ~{expected_minutes:.1f} minutes")
print(f"95% Confidence Interval: {lower_bound:.1f} - {upper_bound:.1f}")

print("\nKey factors supporting this prediction:")
factors = [
    f"Recent performance: averaging {recent_avg:.1f} rebounds over last 10 games",
    f"Performance vs similar defensive teams: {similar_def_avg:.1f} rebounds",
    f"Expected minutes: ~{expected_minutes:.1f} min",
    f"Opponent's defensive rating: 115.2 (below average)"
]

for i, factor in enumerate(factors, 1):
    print(f"{i}. {factor}")

print("\nThis prediction has been adjusted for the team's below-average defense and pace factors.")