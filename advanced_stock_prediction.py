# pip install tensorflow textblob pandas-ta requests
# Advanced Stock Prediction using LSTM
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt
from textblob import TextBlob
import pandas_ta as ta
import requests

def get_stock_data(symbol, start_date, end_date):
    stock = yf.download(symbol, start=start_date, end=end_date)
    return stock

def add_technical_indicators(df):
    # Adding RSI
    df['RSI'] = df.ta.rsi()
    # Adding MACD
    macd = df.ta.macd()
    df = pd.concat([df, macd], axis=1)
    # Adding Bollinger Bands
    bb = df.ta.bbands()
    df = pd.concat([df, bb], axis=1)
    return df

def get_news_sentiment(symbol):
    # Using News API to get news sentiment (you'll need an API key)
    api_key = "YOUR_NEWS_API_KEY"
    url = f"https://newsapi.org/v2/everything?q={symbol}&apiKey={api_key}"
    response = requests.get(url)
    sentiment_scores = []
    
    if response.status_code == 200:
        news = response.json()
        for article in news.get('articles', [])[:10]:
            blob = TextBlob(article['title'] + " " + article['description'])
            sentiment_scores.append(blob.sentiment.polarity)
    
    return np.mean(sentiment_scores) if sentiment_scores else 0

def prepare_lstm_data(data, look_back=60):
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)
    
    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i])
        y.append(scaled_data[i, 0])
    
    return np.array(X), np.array(y), scaler

def create_lstm_model(input_shape):
    model = Sequential([
        LSTM(units=50, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(units=50, return_sequences=True),
        Dropout(0.2),
        LSTM(units=50),
        Dropout(0.2),
        Dense(units=1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def main():
    # Parameters
    symbol = 'RELIANCE.NS'
    start_date = '2020-01-01'
    end_date = '2023-12-31'
    look_back = 60
    
    # Get stock data
    df = get_stock_data(symbol, start_date, end_date)
    
    # Add technical indicators
    df = add_technical_indicators(df)
    
    # Add sentiment analysis
    df['Sentiment'] = df.index.map(lambda x: get_news_sentiment(symbol))
    
    # Prepare features
    features = ['Close', 'Volume', 'RSI', 'MACD_12_26_9', 'BBL_5_2.0', 'BBM_5_2.0', 'BBU_5_2.0', 'Sentiment']
    df = df.dropna()
    
    # Prepare data for LSTM
    X, y, scaler = prepare_lstm_data(df[features].values, look_back)
    
    # Split data
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    # Create and train model
    model = create_lstm_model((look_back, len(features)))
    model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1, verbose=1)
    
    # Make predictions
    train_predict = model.predict(X_train)
    test_predict = model.predict(X_test)
    
    # Inverse transform predictions
    train_predict = scaler.inverse_transform(train_predict)
    test_predict = scaler.inverse_transform(test_predict)
    
    # Plot results
    plt.figure(figsize=(15,7))
    plt.plot(df.index[-len(test_predict):], df['Close'][-len(test_predict):], label='Actual Price')
    plt.plot(df.index[-len(test_predict):], test_predict, label='Predicted Price')
    plt.title(f'{symbol} Stock Price Prediction using LSTM')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()