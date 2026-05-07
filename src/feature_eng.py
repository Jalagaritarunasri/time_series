import pandas as pd

def create_features(df):
    df = df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(['State', 'Date'])

    # 1. Day of week, Month, Holiday flag
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['month'] = df['Date'].dt.month
    # Simple holiday flag for the last two weeks of the year
    df['is_holiday_season'] = df['month'].apply(lambda x: 1 if x == 12 else 0)
    
    # 2. Lag features (t-1, t-7, t-30) 
    # Note: Since the data is weekly, lag_1 is 1 week ago.
    for lag in [1, 7, 30]:
        df[f'lag_{lag}'] = df.groupby('State')['Total'].shift(lag)

    # 3. Rolling mean / std (using a 4-week window)
    df['rolling_mean_4'] = df.groupby('State')['Total'].transform(
        lambda x: x.rolling(window=4).mean()
    )
    df['rolling_std_4'] = df.groupby('State')['Total'].transform(
        lambda x: x.rolling(window=4).std()
    )

    # Remove rows where lags haven't "filled in" yet (NaNs)
    return df.dropna()

if __name__ == "__main__":
    # Load the file you created in the last step
    try:
        df = pd.read_csv('cleaned_data.csv')
        featured_df = create_features(df)
        
        # Save for the modeling step
        featured_df.to_csv('featured_data.csv', index=False)
        print("✅ Feature engineering complete! Saved to 'featured_data.csv'")
        print(featured_df.head())
    except FileNotFoundError:
        print("❌ Error: 'cleaned_data.csv' not found. Run preprocessing first!")