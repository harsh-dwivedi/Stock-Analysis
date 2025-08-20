"""
Advanced Stock Market Prediction Project Documentation
===================================================

Project Overview:
----------------
This project (advanced_stock_prediction.py) is a comprehensive stock price prediction system 
that uses LSTM (Long Short-Term Memory) neural networks to predict future stock prices.

Key Components:
--------------

1. Data Collection (get_stock_data function)
   - Uses yfinance library to fetch historical stock data
   - Default stock: Reliance Industries (RELIANCE.NS)
   - Data includes: Open, High, Low, Close prices and Volume
   - Time period: 2020-01-01 to 2023-12-31

2. Technical Indicators (add_technical_indicators function)
   - RSI (Relative Strength Index)
     * Measures momentum and overbought/oversold conditions
     * Range: 0-100 (>70: overbought, <30: oversold)
   
   - MACD (Moving Average Convergence Divergence)
     * Trend-following momentum indicator
     * Shows relationship between two moving averages
   
   - Bollinger Bands
     * Shows volatility and price levels
     * Includes Upper Band, Middle Band, Lower Band

3. Sentiment Analysis (get_news_sentiment function)
   - Analyzes news sentiment using NewsAPI
   - Processes news titles and descriptions
   - Returns sentiment score (-1 to +1)
   - Negative: Bearish sentiment
   - Positive: Bullish sentiment

4. Data Preparation (prepare_lstm_data function)
   - Look-back period: 60 days
   - Feature scaling using MinMaxScaler (0 to 1)
   - Creates sequences for LSTM input
   - Features used:
     * Close Price
     * Volume
     * RSI
     * MACD
     * Bollinger Bands
     * Sentiment Score

5. LSTM Model Architecture (create_lstm_model function)
   - Three LSTM layers with 50 units each
   - Dropout layers (0.2) for preventing overfitting
   - Dense layer for final prediction
   - Architecture:
     Layer 1: LSTM(50) + Dropout(0.2)
     Layer 2: LSTM(50) + Dropout(0.2)
     Layer 3: LSTM(50) + Dropout(0.2)
     Layer 4: Dense(1)

6. Training Process (in main function)
   - Data split: 80% training, 20% testing
   - Validation split: 10% of training data
   - Epochs: 50
   - Batch size: 32
   - Loss function: Mean Squared Error
   - Optimizer: Adam

7. Visualization
   - Plots actual vs predicted prices
   - Blue line: Actual prices
   - Orange line: Predicted prices

Usage Instructions:
-----------------
1. Installation Requirements:
   ```bash
   pip install tensorflow textblob pandas-ta requests yfinance