import pandas as pd
import numpy as np

def load_and_clean_data(file_path):
    # Load the data
    df = pd.read_excel(file_path)
    
    # Convert Date to datetime objects
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Sort by State and Date
    df = df.sort_values(['State', 'Date'])
    
    # aggregate to weekly level per state (Total sales)
    # This handles cases where there might be multiple categories per date
    df_weekly = df.groupby(['State', pd.Grouper(key='Date', freq='W')]).agg({
        'Total': 'sum'
    }).reset_index()
    
    return df_weekly

def handle_missing_dates(df):
    """Ensures every state has a continuous weekly timeline."""
    states = df['State'].unique()
    processed_dfs = []
    
    for state in states:
        state_df = df[df['State'] == state].set_index('Date')
        # Reindex to fill missing weeks in the range
        full_range = pd.date_range(start=state_df.index.min(), end=state_df.index.max(), freq='W')
        state_df = state_df.reindex(full_range)
        state_df['State'] = state
        # Linear interpolation for missing sales values
        state_df['Total'] = state_df['Total'].interpolate(method='linear')
        processed_dfs.append(state_df.reset_index().rename(columns={'index': 'Date'}))
        
    return pd.concat(processed_dfs)

if __name__ == "__main__":
    # Use the exact name of the file you have in your explorer
    raw_data = load_and_clean_data('data/data.xlsx') 
    clean_data = handle_missing_dates(raw_data)
    print(clean_data.head())
    
    # Save it to the root or a data folder if you have one
    clean_data.to_csv('cleaned_data.csv', index=False)