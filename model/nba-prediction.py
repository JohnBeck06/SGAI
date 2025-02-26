import pandas as pd

# Define the correct path to the CSV file
csv_file_path = r"C:\Users\jjbec\OneDrive\Desktop\SGAI\csv-files\player_stats.csv"

try:
    # Load the CSV file into a DataFrame
    df = pd.read_csv(csv_file_path)
    
    # Normalize column names to avoid formatting issues
    df.columns = df.columns.str.strip().str.upper().str.replace(' ', '_')

    # Display the available column names
    print("Available Columns in CSV:")
    print(df.columns)
    
    # Display the most recent stat line
    most_recent_game = df.iloc[-1]
    
    # Filter specific stats with updated column names
    important_stats = ["GAME_DATES", "OPP_TEAMS", "PTS", "AST", "TRB", "MINUTES_PLAYED"]
    filtered_stats = most_recent_game[important_stats]
    
    # Extract only the first index from the "PTS" column
    filtered_stats["PTS"] = filtered_stats["PTS"].split(",")[0]
    
    print("\nFiltered Stat Line (Date, Opponent, Points, Assists, Rebounds, Minutes Played):")
    print(filtered_stats)

except FileNotFoundError as e:
    print(f"Error: {e}")
    print("Please check the file path and make sure the CSV file exists.")
except KeyError as e:
    print(f"Column not found: {e}")
    print("Please check the column names in the CSV file.")
