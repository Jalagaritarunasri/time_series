import pandas as pd
import numpy as np
import os
import pickle
import warnings
from xgboost import XGBRegressor
from prophet import Prophet
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.metrics import mean_squared_error

# Suppress warnings for a clean production output
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

def train_and_evaluate(df):
    states = df['State'].unique()
    best_models = {}
    features = ['day_of_week', 'month', 'is_holiday_season', 'lag_1', 'lag_7', 'lag_30', 'rolling_mean_4', 'rolling_std_4']

    for state in states:
        print(f"\n🚀 Training models for: {state}")
        state_df = df[df['State'] == state].sort_values('Date')
        
        # Split (Last 8 weeks for validation)
        train = state_df.iloc[:-8]
        test = state_df.iloc[-8:]
        
        # 1. XGBOOST
        xgb = XGBRegressor(n_estimators=50, learning_rate=0.1)
        xgb.fit(train[features], train['Total'])
        xgb_rmse = np.sqrt(mean_squared_error(test['Total'], xgb.predict(test[features])))
        
        # 2. PROPHET
        m = Prophet(weekly_seasonality=True, daily_seasonality=False, yearly_seasonality=True)
        m.fit(train[['Date', 'Total']].rename(columns={'Date': 'ds', 'Total': 'y'}))
        forecast = m.predict(m.make_future_dataframe(periods=8, freq='W'))
        prophet_rmse = np.sqrt(mean_squared_error(test['Total'], forecast.iloc[-8:]['yhat']))

        # 3. SARIMA
        try:
            sarima_res = SARIMAX(train['Total'], order=(1,1,1), seasonal_order=(1,1,1,52)).fit(disp=False)
            sarima_rmse = np.sqrt(mean_squared_error(test['Total'], sarima_res.get_forecast(steps=8).predicted_mean))
        except: sarima_rmse = float('inf')

        # 4. LSTM
        X_train = train[features].values.reshape((train[features].shape[0], 1, len(features)))
        y_train = train['Total'].values
        X_test = test[features].values.reshape((test[features].shape[0], 1, len(features)))
        
        lstm = Sequential([
            LSTM(32, activation='relu', input_shape=(1, len(features))),
            Dense(1)
        ])
        lstm.compile(optimizer='adam', loss='mse')
        lstm.fit(X_train, y_train, epochs=10, verbose=0)
        lstm_rmse = np.sqrt(mean_squared_error(test['Total'], lstm.predict(X_test).flatten()))

        # Select Winner
        results = {'xgboost': xgb_rmse, 'prophet': prophet_rmse, 'sarima': sarima_rmse, 'lstm': lstm_rmse}
        winner = min(results, key=results.get)
        print(f"Winner: {winner} (RMSE: {results[winner]:.2f})")

        # Save model objects
        if winner == 'xgboost': best_models[state] = {'type': 'xgboost', 'model': xgb}
        elif winner == 'prophet': best_models[state] = {'type': 'prophet', 'model': m}
        elif winner == 'sarima': best_models[state] = {'type': 'sarima', 'model': sarima_res}
        else: best_models[state] = {'type': 'lstm', 'model': lstm}

    with open('models/champion_models.pkl', 'wb') as f:
        pickle.dump(best_models, f)
    print("\n✅ All Champion Models Saved.")

if __name__ == "__main__":
    if not os.path.exists('models'): os.makedirs('models')
    df = pd.read_csv('featured_data.csv')
    train_and_evaluate(df)