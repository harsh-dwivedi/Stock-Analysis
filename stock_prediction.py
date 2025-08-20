# pip install yfinance pandas numpy scikit-learn matplotlib
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

def get_stock_data(symbol, start_date, end_date):
    stock = yf.download(symbol, start=start_date, end=end_date)
    return stock

def prepare_data(stock_data, prediction_days=30):
    # Prepare the data for prediction
    stock_data['Prediction'] = stock_data['Close'].shift(-prediction_days)
    X = np.array(stock_data.drop(['Prediction'], 1))[:-prediction_days]
    y = np.array(stock_data['Prediction'])[:-prediction_days]
    return X, y

def train_model(X, y):
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    # Create and train the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Test the model
    confidence = model.score(X_test, y_test)
    return model, confidence

def main():
    # Get stock data
    symbol = 'RELIANCE.NS'  # Reliance Industries NSE
    start_date = '2020-01-01'
    end_date = '2023-12-31'
    
    stock_data = get_stock_data(symbol, start_date, end_date)
    X, y = prepare_data(stock_data)
    
    model, confidence = train_model(X, y)
    print(f"Model Confidence Score: {confidence}")
    
    # Plot the results
    plt.figure(figsize=(12,6))
    plt.plot(stock_data['Close'], label='Actual Prices')
    plt.title(f'{symbol} Stock Price Prediction')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()