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

#################################################
####### OPPONENT CONFIGURATION (EDIT HERE) ######
#################################################
# Change these values to predict against different teams
NEXT_OPPONENT = "DEN"  # Team code (e.g., "DEN" for Denver, "LAL" for Lakers)
IS_HOME_GAME = True    # True for home game, False for away
DAYS_REST = 2          # Number of days rest before the game
#################################################
#################################################

# Load the player statistics data
player_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv'
player_data = pd.read_csv(player_file_path)

# Load team statistics data
team_file_path = r'C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\team_stats.csv'
try:
    team_data = pd.read_csv(team_file_path)
    print(f"Team stats loaded successfully. {len(team_data)} teams found.")
except Exception as e:
    print(f"Error loading team stats: {str(e)}")
    team_data = None

# Handle 'DNP' and missing values correctly
player_data = player_data.replace('DNP', np.nan)
player_data['YEAR'] = pd.to_numeric(player_data['YEAR'], errors='coerce')

# Convert relevant columns to numeric - matching the actual column names in your data
cols_to_convert = [
    'USG_PCT', 'OFF_RTG', 'AST', 'TRB', 'ORB', 'DRB', 'TS_PCT', 'EFG_PCT', 
    'PTS', 'TRB_PCT', 'ORB_PCT', 'DRB_PCT', 'STL', 'BLK', 'TOV', 'AST_PCT', 
    'STL_PCT', 'BLK_PCT', 'OPP_SRS', 'OPP_PACE', 'OPP_OFF_RTG', 'OPP_DEF_RTG',
    'FGA', 'FG3A', 'FTA', 'FGPCT', 'FG3PCT', 'FTPCT'  # Fixed column names to match dataset
]

for col in cols_to_convert:
    if col in player_data.columns:
        player_data[col] = pd.to_numeric(player_data[col], errors='coerce')

# Better minutes played conversion - all values are in MM:SS format based on our data inspection
def convert_minutes_played(minutes_str):
    if pd.isna(minutes_str) or minutes_str == 'DNP' or minutes_str == 0 or minutes_str == '':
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
print(f"Minutes played (first 5 values): {player_data['MINUTES_PLAYED'].head().tolist()}")

# Handle missing values, but keep some rows that might be DNP for other reasons
try:
    # Flag active games (those with points data)
    player_data['ACTIVE'] = ~player_data['PTS'].isna()
    
    # Make sure we keep game data even if some stats are missing
    player_data = player_data.dropna(subset=['GAME_NUMBER', 'GAME_DATE'], how='all')
    
    print(f"Active games with points data: {player_data['ACTIVE'].sum()} of {len(player_data)}")
except Exception as e:
    print(f"Error flagging active games: {str(e)}")
    # Default to all games being active if there's an error
    player_data['ACTIVE'] = True

# Fix date format for proper time series analysis
player_data['GAME_DATE'] = pd.to_datetime(player_data['GAME_DATE'], errors='coerce')
player_data = player_data.sort_values(by='GAME_DATE')

# ==========================================
# ENHANCED FEATURE ENGINEERING FOR POINTS PREDICTION
# ==========================================

# Add game location flag (1 for home, 0 for away)
player_data['HOME_GAME'] = (player_data['GAME_LOCATIONS'] != '@').astype(int)

# Calculate days since last game (rest days)
player_data['DAYS_REST'] = player_data['GAME_DATE'].diff().dt.days.fillna(3)  # Default 3 days for first game
player_data.loc[player_data['DAYS_REST'] > 10, 'DAYS_REST'] = 10  # Cap at 10 days

# Flag for back-to-back games
player_data['BACK_TO_BACK'] = (player_data['DAYS_REST'] == 1).astype(int)

# Create comprehensive scoring efficiency metrics
player_data['SCORING_EFFICIENCY'] = player_data['PTS'].astype(float) / player_data['FGA'].astype(float).replace(0, 1)

# Calculate points per minute
player_data['PTS_PER_MIN'] = player_data['PTS'].astype(float) / player_data['MINUTES_PLAYED'].astype(float).replace(0, 1)

# Points distribution by shot type - using correct column names
player_data['PCT_PTS_FG3'] = 3 * player_data['FG3PCT'].astype(float) * player_data['FG3A'].astype(float) / player_data['PTS'].astype(float).replace(0, 1)
player_data['PCT_PTS_FT'] = player_data['FTPCT'].astype(float) * player_data['FTA'].astype(float) / player_data['PTS'].astype(float).replace(0, 1)
player_data['PCT_PTS_FG2'] = 1 - (player_data['PCT_PTS_FG3'] + player_data['PCT_PTS_FT'])

# Ensure GAME_SCORE is properly converted to numeric
player_data['GAME_SCORE'] = pd.to_numeric(player_data['GAME_SCORE'], errors='coerce')

# Scoring load metrics - ensuring all values are properly numeric
player_data['SCORING_LOAD'] = player_data['PTS'].astype(float) / player_data['GAME_SCORE'].astype(float).replace(0, 1)
player_data['USAGE_EFFICIENCY'] = player_data['PTS'].astype(float) / player_data['USG_PCT'].astype(float).replace(0, 1)

# Calculate shot quality metrics
# Ensure we're handling the data types correctly - convert to numeric first
player_data['TS_PCT'] = pd.to_numeric(player_data['TS_PCT'], errors='coerce')
player_data['EFG_PCT'] = pd.to_numeric(player_data['EFG_PCT'], errors='coerce')
player_data['SHOT_QUALITY'] = (player_data['TS_PCT'] * player_data['EFG_PCT']) ** 0.5

# Overall player efficiency metrics
player_data['SCORER_EFF'] = (
    player_data['PTS'] + 
    (0.5 * player_data['AST']) - 
    (0.5 * player_data['TOV']) + 
    (0.5 * player_data['FGPCT'] * 100) +  # Using correct column name
    (0.5 * player_data['FTPCT'] * 100)    # Using correct column name
)

# Create rolling averages with different windows
for window in [3, 5, 10]:
    player_data[f'PTS_ROLLING_{window}'] = player_data['PTS'].rolling(window=window, min_periods=1).mean()
    player_data[f'FGA_ROLLING_{window}'] = player_data['FGA'].rolling(window=window, min_periods=1).mean()
    player_data[f'TS_PCT_ROLLING_{window}'] = player_data['TS_PCT'].rolling(window=window, min_periods=1).mean()
    player_data[f'USG_PCT_ROLLING_{window}'] = player_data['USG_PCT'].rolling(window=window, min_periods=1).mean()
    player_data[f'MINUTES_ROLLING_{window}'] = player_data['MINUTES_PLAYED'].rolling(window=window, min_periods=1).mean()
    player_data[f'SCORER_EFF_ROLLING_{window}'] = player_data['SCORER_EFF'].rolling(window=window, min_periods=1).mean()
    
    # Rolling standard deviations to capture volatility
    player_data[f'PTS_STD_{window}'] = player_data['PTS'].rolling(window=window, min_periods=2).std().fillna(0)

# Exponentially weighted moving averages (recent games weighted more heavily)
player_data['PTS_EWM'] = player_data['PTS'].ewm(span=5, min_periods=1).mean()
player_data['FGA_EWM'] = player_data['FGA'].ewm(span=5, min_periods=1).mean()
player_data['TS_PCT_EWM'] = player_data['TS_PCT'].ewm(span=5, min_periods=1).mean()
player_data['MINUTES_EWM'] = player_data['MINUTES_PLAYED'].ewm(span=5, min_periods=1).mean()

# Scoring momentum - is the player's scoring trending up or down?
player_data['PTS_TREND'] = player_data['PTS_ROLLING_5'] - player_data['PTS_ROLLING_10']
player_data['SCORING_MOMENTUM'] = player_data['PTS'].diff().rolling(window=3).mean()

# Calculate the player's history against specific opponents
try:
    opponent_avg_points = player_data.groupby('OPP_TEAM')['PTS'].mean().to_dict()
    player_data['OPP_HISTORICAL_PTS'] = player_data['OPP_TEAM'].map(opponent_avg_points).fillna(player_data['PTS'].mean())
    
    # Calculate opponent defensive strength
    player_data['OPP_DEF_FACTOR'] = player_data['OPP_DEF_RTG'] / player_data['OPP_DEF_RTG'].mean()
except:
    print("Warning: OPP_TEAM data might be missing. Skipping opponent-specific features.")

# Game context features
player_data['HIGH_USAGE_GAME'] = (player_data['USG_PCT'] > player_data['USG_PCT'].mean() + player_data['USG_PCT'].std()).astype(int)
player_data['HIGH_MINUTES_GAME'] = (player_data['MINUTES_PLAYED'] > player_data['MINUTES_PLAYED'].mean() + 5).astype(int)

# Create interactions between key features
# Make sure these calculations are using numeric data
player_data['MINUTES_X_USG_PCT'] = player_data['MINUTES_PLAYED'].astype(float) * player_data['USG_PCT'].astype(float)
player_data['MINUTES_X_TS_PCT'] = player_data['MINUTES_PLAYED'].astype(float) * player_data['TS_PCT'].astype(float)
player_data['USG_PCT_X_TS_PCT'] = player_data['USG_PCT'].astype(float) * player_data['TS_PCT'].astype(float)

# Game pace adjustment
player_data['PACE_ADJUSTMENT'] = player_data['OPP_PACE'] / player_data['OPP_PACE'].mean()
player_data['EXPECTED_POINTS'] = player_data['PTS_ROLLING_5'] * player_data['PACE_ADJUSTMENT']

# Added features for points prediction
# Ensure we're working with numeric values
player_data['FG3A'] = pd.to_numeric(player_data['FG3A'], errors='coerce')
player_data['FGA'] = pd.to_numeric(player_data['FGA'], errors='coerce')
player_data['FTA'] = pd.to_numeric(player_data['FTA'], errors='coerce')

player_data['FG3_TO_FGA_RATIO'] = player_data['FG3A'] / player_data['FGA'].replace(0, 1)
player_data['FT_TO_FGA_RATIO'] = player_data['FTA'] / player_data['FGA'].replace(0, 1)

# Create comprehensive composite scoring formula
try:
    # First verify all components are properly numeric
    for col in ['PTS', 'USG_PCT', 'OFF_RTG']:
        player_data[col] = pd.to_numeric(player_data[col], errors='coerce')
    
    # Now create the composite score
    player_data['COMPOSITE_SCORE'] = (
        (0.6 * player_data['PTS']) +
        (0.2 * player_data['USG_PCT']) +
        (0.2 * player_data['OFF_RTG'])
    )
    
    # Calculate running mean & standard deviation of COMPOSITE_SCORE
    player_data['COMPOSITE_SCORE_ROLLING_MEAN'] = player_data['COMPOSITE_SCORE'].rolling(window=20, min_periods=1).mean()
    player_data['COMPOSITE_SCORE_ROLLING_STD'] = player_data['COMPOSITE_SCORE'].rolling(window=20, min_periods=2).std().fillna(0)
    
    # Flag games within 1 standard deviation of the rolling mean
    player_data['WITHIN_STD_DEV'] = (
        (player_data['COMPOSITE_SCORE'] >= (player_data['COMPOSITE_SCORE_ROLLING_MEAN'] - player_data['COMPOSITE_SCORE_ROLLING_STD'])) &
        (player_data['COMPOSITE_SCORE'] <= (player_data['COMPOSITE_SCORE_ROLLING_MEAN'] + player_data['COMPOSITE_SCORE_ROLLING_STD']))
    ).astype(int)
    
    print(f"Games within 1 std dev: {player_data['WITHIN_STD_DEV'].sum()} of {len(player_data)}")
except Exception as e:
    print(f"Error creating composite score: {str(e)}")
    # Create default WITHIN_STD_DEV column if the composite score calculation fails
    player_data['WITHIN_STD_DEV'] = 1  # Default to including all games

# Clean up any infinities or NaNs
player_data = player_data.replace([np.inf, -np.inf], np.nan)

# Print values before filtering
original_count = len(player_data)
active_count = player_data[player_data['ACTIVE']].shape[0]
print(f"Original rows: {original_count}, Active rows: {active_count}")

# Filter active games with standard deviation filtering for model training
try:
    active_games = player_data[(player_data['ACTIVE']) & (player_data['WITHIN_STD_DEV'] == 1)].copy()
    print(f"Filtered rows after std dev filter: {len(active_games)}")
    
    # If we've filtered too aggressively, fall back to just active games
    if len(active_games) < 50:  # Ensure we have enough data for training
        print("Warning: Too few games after std dev filtering. Falling back to all active games.")
        active_games = player_data[player_data['ACTIVE']].copy()
except Exception as e:
    print(f"Error during filtering: {str(e)}")
    # Fallback to just active games
    active_games = player_data[player_data['ACTIVE']].copy()
    
print(f"Final training set size: {len(active_games)} games")

# ==========================================
# FEATURE SELECTION AND MODEL TRAINING
# ==========================================

# Define features with our engineered features optimized for points prediction
features = [
    # Basic stats
    'MINUTES_PLAYED', 'USG_PCT', 'TS_PCT', 'EFG_PCT', 'FGA', 'FG3A', 'FTA',
    'FGPCT', 'FG3PCT', 'FTPCT', 'OFF_RTG',  # Fixed column names to match dataset
    
    # Derived metrics
    'SCORING_EFFICIENCY', 'PTS_PER_MIN', 'SHOT_QUALITY', 'SCORER_EFF',
    'FG3_TO_FGA_RATIO', 'FT_TO_FGA_RATIO',
    
    # Rolling averages
    'PTS_ROLLING_3', 'PTS_ROLLING_5', 'PTS_ROLLING_10',
    'FGA_ROLLING_5', 'TS_PCT_ROLLING_5', 'USG_PCT_ROLLING_5',
    'MINUTES_ROLLING_5', 'SCORER_EFF_ROLLING_5',
    
    # Variability metrics
    'PTS_STD_5',
    
    # Weighted averages
    'PTS_EWM', 'FGA_EWM', 'TS_PCT_EWM', 'MINUTES_EWM',
    
    # Trend indicators
    'PTS_TREND', 'SCORING_MOMENTUM',
    
    # Game context
    'HOME_GAME', 'DAYS_REST', 'BACK_TO_BACK',
    'HIGH_USAGE_GAME', 'HIGH_MINUTES_GAME',
    
    # Interactions
    'MINUTES_X_USG_PCT', 'MINUTES_X_TS_PCT', 'USG_PCT_X_TS_PCT',
    'EXPECTED_POINTS',
    
    # Opponent factors
    'OPP_DEF_RTG', 'OPP_PACE'
]

# Add opponent-specific features if they exist
if 'OPP_HISTORICAL_PTS' in active_games.columns:
    if 'OPP_HISTORICAL_PTS' not in features:
        features.append('OPP_HISTORICAL_PTS')
if 'OPP_DEF_FACTOR' in active_games.columns:
    if 'OPP_DEF_FACTOR' not in features:
        features.append('OPP_DEF_FACTOR')

# Add any features from original model that aren't in our new list
original_features = [
    'AST', 'TOV', 'AST_PCT', 'OPP_OFF_RTG'
]

for feat in original_features:
    if feat not in features and feat in active_games.columns:
        features.append(feat)

# Ensure all features exist in the dataframe
features = [f for f in features if f in active_games.columns]

target = 'PTS'

# Prepare data for modeling - with enhanced error checking
try:
    X = active_games[features].select_dtypes(include=[np.number])
    
    # Check for any features that weren't found
    missing_features = [f for f in features if f not in X.columns]
    if missing_features:
        print(f"Warning: Could not find these features: {missing_features}")
    
    # Ensure we have the target variable
    if target not in active_games.columns:
        raise ValueError(f"Target column '{target}' not found in dataset")
    
    y = active_games[target]
    
    # First handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    # Scale features
    scaler = RobustScaler()  # More robust to outliers than MinMaxScaler
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns)
    
    print(f"Final dataset size for modeling: {len(X_scaled)} rows with {len(X_scaled.columns)} features")
except Exception as e:
    print(f"Error preparing data for modeling: {str(e)}")
    # Create minimal dataset if preparation fails
    print("Creating minimal dataset as fallback")
    minimal_features = ['MINUTES_PLAYED', 'USG_PCT']
    minimal_features = [f for f in minimal_features if f in active_games.columns]
    
    if target not in active_games.columns:
        raise ValueError(f"Target column '{target}' not found, cannot proceed")
    
    X = active_games[minimal_features].select_dtypes(include=[np.number])
    y = active_games[target]
    
    imputer = SimpleImputer(strategy='median')
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imputed), columns=X_imputed.columns)
    
    print(f"Using minimal dataset: {len(X_scaled)} rows with {len(X_scaled.columns)} features")

# Time series cross-validation
tscv = TimeSeriesSplit(n_splits=5)

# Set up an ensemble of models
models = {
    'gradient_boosting': GradientBoostingRegressor(random_state=42),
    'random_forest': RandomForestRegressor(random_state=42),
    'elastic_net': ElasticNet(random_state=42, max_iter=5000),
    'xgboost': XGBRegressor(random_state=42, objective='reg:squarederror')
}

# Check dataset size to determine hyperparameter grid complexity
dataset_size = len(active_games)
print(f"Dataset size for hyperparameter tuning: {dataset_size}")

# Use a simpler grid for smaller datasets to avoid overfitting
if dataset_size < 60:
    print("Using simplified hyperparameter grid due to small dataset size")
    # Hyperparameter grids for each model - simplified for smaller datasets
    param_grids = {
        'gradient_boosting': {
            'max_depth': [3, 4],
            'n_estimators': [50, 100],
            'learning_rate': [0.1],
        },
        'random_forest': {
            'max_depth': [4, 6],
            'n_estimators': [50, 100],
            'min_samples_split': [2],
        },
        'elastic_net': {
            'alpha': [0.01, 0.1],
            'l1_ratio': [0.5, 0.7],
        },
        'xgboost': {
            'max_depth': [3, 5],
            'learning_rate': [0.1],
            'n_estimators': [50, 100],
        }
    }
else:
    # Full hyperparameter grid for larger datasets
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

# Check if we have enough data for cross-validation
if len(X_scaled) < 10:
    print("Warning: Not enough data for cross-validation. Using default parameters.")
    # Use default models without grid search
    for name, model in models.items():
        try:
            print(f"Training {name} with default parameters...")
            model.fit(X_scaled, y)
            
            # Calculate MAE manually
            y_pred = model.predict(X_scaled)
            mae = mean_absolute_error(y, y_pred)
            
            best_models[name] = model
            model_scores[name] = mae
            print(f"{name} MAE with default parameters: {mae:.4f}")
        except Exception as e:
            print(f"Error training {name}: {str(e)}")
else:
    # Full cross-validation with grid search
    for name, model in models.items():
        try:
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
        except Exception as e:
            print(f"Error training {name} with grid search: {str(e)}")
            # Fallback to default model if grid search fails
            try:
                print(f"Falling back to default parameters for {name}...")
                model.fit(X_scaled, y)
                y_pred = model.predict(X_scaled)
                mae = mean_absolute_error(y, y_pred)
                
                best_models[name] = model
                model_scores[name] = mae
                print(f"{name} MAE with default parameters: {mae:.4f}")
            except Exception as e2:
                print(f"Could not train {name} with default parameters either: {str(e2)}")
            

# Select the best performing model
if model_scores:
    try:
        best_model_name = min(model_scores, key=model_scores.get)
        best_model = best_models[best_model_name]
        print(f"\nBest model: {best_model_name} with MAE: {model_scores[best_model_name]:.4f}")
    except Exception as e:
        print(f"Error selecting best model: {str(e)}")
        # Fallback to gradient boosting if there's an issue
        print("Falling back to gradient boosting as the default model.")
        best_model_name = 'gradient_boosting'
        best_model = best_models.get('gradient_boosting')
        if best_model is None and 'xgboost' in best_models:
            best_model_name = 'xgboost'
            best_model = best_models['xgboost']
else:
    print("No models were successfully trained. Creating a basic model.")
    # Create a basic gradient boosting model
    best_model = GradientBoostingRegressor(random_state=42)
    best_model.fit(X_scaled, y)
    best_model_name = 'gradient_boosting'

# Get feature importances from tree-based models
try:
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
except Exception as e:
    print(f"Error getting feature importances: {str(e)}")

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
            
            # Round prediction to nearest whole number (more realistic for points)
            y_pred_rounded = round(y_pred)
            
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
            
            print(f"Game {game_date} vs {opponent} (played {minutes:.1f} mins): Predicted = {y_pred_rounded:.0f}, Actual = {y_actual} (Error: {error:.1f})")
        except Exception as e:
            print(f"Error evaluating game: {str(e)}")
    
    if recent_errors:
        avg_error = sum(recent_errors) / len(recent_errors)
        print(f"\nAverage error for last {len(recent_errors)} games: {avg_error:.2f}")
        
        mse = mean_squared_error(actuals, predictions)
        mae = mean_absolute_error(actuals, predictions)
        r2 = r2_score(actuals, predictions)
        print(f"Mean Squared Error: {mse:.2f}")
        print(f"Mean Absolute Error: {mae:.2f}")
        print(f"R² Score: {r2:.4f}")
    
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
        
        # Update opponent-specific metrics if we have data
        if 'OPP_HISTORICAL_PTS' in next_game.columns and opponent in opponent_avg_points:
            next_game['OPP_HISTORICAL_PTS'] = opponent_avg_points[opponent]
    
    if is_home is not None:
        next_game['HOME_GAME'] = 1 if is_home else 0
    
    if days_rest is not None:
        next_game['DAYS_REST'] = min(days_rest, 10)  # Cap at 10 days
        next_game['BACK_TO_BACK'] = 1 if days_rest == 1 else 0
    
    if minutes is not None:
        next_game['MINUTES_PLAYED'] = minutes
        next_game['HIGH_MINUTES_GAME'] = (minutes > active_games['MINUTES_PLAYED'].mean() + 5).astype(int)
    
    # Update rolling averages and other time-dependent features
    last_n_pts = recent_games['PTS'].values
    
    next_game['PTS_ROLLING_3'] = np.mean(last_n_pts[-3:])
    next_game['PTS_ROLLING_5'] = np.mean(last_n_pts[-5:])
    next_game['PTS_ROLLING_10'] = np.mean(last_n_pts[-10:])
    next_game['PTS_STD_5'] = np.std(last_n_pts[-5:]) if len(last_n_pts) >= 5 else 0
    
    # Calculate expected minutes based on recent games if not specified
    if minutes is None:
        next_game['MINUTES_PLAYED'] = recent_games['MINUTES_PLAYED'].mean()
    
    next_game['MINUTES_ROLLING_5'] = recent_games['MINUTES_PLAYED'].tail(5).mean()
    
    if 'MINUTES_EWM' in next_game.columns:
        next_game['MINUTES_EWM'] = recent_games['MINUTES_PLAYED'].ewm(span=5, min_periods=1).mean().iloc[-1]
    
    # Update shooting metrics rolling averages
    if 'FGA_ROLLING_5' in next_game.columns and 'FGA' in recent_games.columns:
        next_game['FGA_ROLLING_5'] = recent_games['FGA'].tail(5).mean()
    
    if 'TS_PCT_ROLLING_5' in next_game.columns and 'TS_PCT' in recent_games.columns:
        next_game['TS_PCT_ROLLING_5'] = recent_games['TS_PCT'].tail(5).mean()
    
    # Update trend indicators
    if 'PTS_TREND' in next_game.columns:
        next_game['PTS_TREND'] = next_game['PTS_ROLLING_5'] - next_game['PTS_ROLLING_10']
    
    if 'SCORING_MOMENTUM' in next_game.columns:
        # Calculate recent game-to-game point differences
        recent_diffs = np.diff(recent_games['PTS'].tail(4).values)
        next_game['SCORING_MOMENTUM'] = np.mean(recent_diffs) if len(recent_diffs) > 0 else 0
    
    # Update minutes interactions
    for col in ['USG_PCT', 'TS_PCT']:
        interaction_col = f'MINUTES_X_{col}'
        if col in next_game.columns and interaction_col in next_game.columns:
            next_game[interaction_col] = next_game['MINUTES_PLAYED'] * next_game[col]
    
    # Update USG_PCT and TS_PCT interaction
    if 'USG_PCT_X_TS_PCT' in next_game.columns:
        next_game['USG_PCT_X_TS_PCT'] = next_game['USG_PCT'] * next_game['TS_PCT']
    
    # Update expected points
    if 'PACE_ADJUSTMENT' in next_game.columns and 'PTS_ROLLING_5' in next_game.columns:
        next_game['EXPECTED_POINTS'] = next_game['PTS_ROLLING_5'] * next_game['PACE_ADJUSTMENT']
    
    # Prepare features for prediction
    X_next = next_game[features].select_dtypes(include=[np.number])
    
    # Ensure columns match training data
    X_next = X_next.reindex(columns=X.columns, fill_value=0)
    
    # Process with imputer and scaler
    X_next_imp = pd.DataFrame(imputer.transform(X_next), columns=X_next.columns)
    X_next_scaled = pd.DataFrame(scaler.transform(X_next_imp), columns=X_next_imp.columns)
    
    # Make prediction
    prediction = best_model.predict(X_next_scaled)[0]
    
    # Round to nearest whole number for points
    prediction_rounded = round(prediction)
    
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
try:
    # We'll use the values defined in the configuration section
    expected_minutes = active_games['MINUTES_PLAYED'].tail(5).mean()
    
    # Try to find most common recent opponent not played recently
    # This is just for informational purposes if someone wants suggestions
    recent_opponents = set(active_games['OPP_TEAM'].tail(5).values)
    all_opponents = set(active_games['OPP_TEAM'].unique())
    possible_next = all_opponents - recent_opponents
    if possible_next:
        print(f"Suggested opponents not played recently: {', '.join(list(possible_next))}")
except Exception as e:
    print(f"Error inferring potential opponents: {str(e)}")

# Make prediction with available information
print("\n=========================================")
print("PRELIMINARY PREDICTION FOR NEXT GAME")
print("=========================================")

next_pred, lower, upper = predict_next_game(
    opponent=next_opponent, 
    is_home=is_home_game, 
    days_rest=rest_days,
    minutes=expected_minutes
)

if next_pred is not None:
    print(f"Predicted points: {next_pred:.0f}")
    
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