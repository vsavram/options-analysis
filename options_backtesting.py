#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Options Strategy Backtesting

This is a tool that backtests options trading strategies
"""

import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from polygon import RESTClient
import yfinance as yf
from datetime import date, timedelta
from py_vollib.black_scholes_merton import implied_volatility
import time

from stock_helpers import get_stock_data
from options_backtesting_helpers import (
    get_strike_interval,
    create_straddle_returns,
    calculate_historical_pe,
    get_current_pe_z_scores
)
from option_strategies import (
    run_strategy_1,
    get_strategy_1_performance,
    run_strategy_2,
    get_strategy_2_performance,
    run_strategy_3,
    run_strategy_4,
    run_strategy_5
)
from volatility_helpers import (
    calculate_realized_vol,
    create_ATM_IV_column,
    plot_ATM_IV,
    plot_RV,
    get_current_IV_z_scores,
    get_current_spread_z_scores
)
from option_performance_helpers import (
    generate_performance_metrics,
    calculate_equal_weight_performance,
    calculate_equal_weight_industry_performance,
    calculate_zscore_weight_performance,
    #calculate_zscore_weight_industry_performance
)

#===========================================================================================
# Connect to Massive (stock/option API) and define underlyings of interest
#===========================================================================================

# Connect to Massive (Polygon)
load_dotenv()
client = RESTClient(os.getenv("API_KEY"))

# Risk-free rate (based on current 3-month T-bill)
rf = 0.0414

ticker_dict = {
    'Tech': ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'TSLA', 'NFLX', 'AMD', 'CRWD', 'CRWV'],
    'FinTech': ['V', 'MA', 'PYPL', 'SOFI', 'COIN', 'AFRM', 'GPN', 'SQ'],
    'Bank': ['JPM', 'BAC', 'MS', 'C'],
    'Energy/Industrials': ['XOM', 'CVX', 'CAT', 'BA', 'GE'],
    'Automotive/Airlines': ['GM', 'F', 'DAL', 'AAL', 'UAL'],
    'Consumer': ['WMT', 'TGT', 'KO', 'PEP', 'PG', 'JNJ', 'MCD', 'SBUX'],
    'Defense': ['LMT', 'RTX', 'GD', 'NOC', 'PLTR', 'BAH']
}

ticker_list = [
    'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'TSLA', 'NFLX', 'AMD', 'CRWD', 'CRWV', # Big Tech
    'V', 'MA', 'PYPL', 'SOFI', 'COIN', 'AFRM', 'GPN', 'SQ', # FinTech
    'JPM', 'BAC', 'MS', 'C', # Banks
    'XOM', 'CVX', 'CAT', 'BA', 'GE', # Energy and Industrials
    'GM', 'F', 'DAL', 'AAL', 'UAL', # Automotive and Airlines
    'WMT', 'TGT', 'KO', 'PEP', 'PG', 'JNJ', 'MCD', 'SBUX', # Consumer
    'LMT', 'RTX', 'GD', 'NOC', 'PLTR', 'BAH' # Defense
]

#===========================================================================================
# Implied Volatility and Realized Volatility
#===========================================================================================

start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()

stock_ticker = 'PLTR'
strike_interval = 2.5

# Pull the relevant stock data
data = get_stock_data(client, stock_ticker, start_date, end_date)

# Calculate the realized volatility using a 30-day rolling window
data = calculate_realized_vol(data, window=30)

# Calculate the 30-day DTE ATM IV for each date using call options
print("Fetching Call Option ATM IV...")
data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='C')
# Calculate the 30-day DTE ATM IV for each date using put options
print("Fetching Put Option ATM IV...")
data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='P')

data.to_csv(f"data/{stock_ticker}_ATM_data.csv", index=True, index_label='Date')

# Generate the plots of ATM IV
atm_iv_plot = plot_ATM_IV(data, stock_ticker, 30)
atm_iv_plot.savefig(f'plots/options/backtesting/{stock_ticker}_ATM_IV_(DTE_of_30).png', bbox_inches='tight')

# Generate the plot of realized volatility
rv_plot = plot_RV(data, stock_ticker, 30)
rv_plot.savefig(f'plots/options/backtesting/{stock_ticker}_Realized_Vol_(DTE_of_30).png', bbox_inches='tight')

#===========================================================================================
# Strategy 1: Long Low IV (Cheap)
#===========================================================================================

performance_data = []

# Strategy parameters
stock_ticker = 'PLTR'
lookback_window = 63 # 3 months
z_threshold = -1
dte_target = 30
strike_interval = 2.5

# Calculate rolling stats for call IV
rolling = data['C_ATM_IV'].rolling(window=lookback_window, min_periods=round(0.75 * lookback_window))
data['C_IV_mean'] = rolling.mean()
data['C_IV_std'] = rolling.std()
data['C_IV_z'] = (data['C_ATM_IV'] - data['C_IV_mean']) / data['C_IV_std']
# Calculate rolling stats for put IV
rolling = data['P_ATM_IV'].rolling(window=lookback_window, min_periods=round(0.75 * lookback_window))
data['P_IV_mean'] = rolling.mean()
data['P_IV_std'] = rolling.std()
data['P_IV_z'] = (data['P_ATM_IV'] - data['P_IV_mean']) / data['P_IV_std']

# Run the strategy for CALLS
c_trades = run_strategy_1(
    client,
    data, 
    stock_ticker, 
    lookback_window=lookback_window, 
    z_threshold=z_threshold, 
    dte_target=dte_target, 
    strike_interval=strike_interval,
    rf=rf,
    op_type='C'
)
# Analyze the performance
return_mean, return_std, sharpe_ratio = generate_performance_metrics(c_trades)
print(f"Mean Return (STD): {return_mean}% ({return_std}%)")
print(f"Sharpe Ratio: {sharpe_ratio}")
performance_data.append({'Ticker': stock_ticker, 
                         'Strategy': 'Long ATM Call', 
                         'Return Mean (%)': return_mean,
                         'Return STD (%)': return_std,
                         'Sharpe Ratio': sharpe_ratio})

# Run the strategy for PUTS
p_trades = run_strategy_1(
    client,
    data, 
    stock_ticker, 
    lookback_window=lookback_window, 
    z_threshold=z_threshold, 
    dte_target=dte_target, 
    strike_interval=strike_interval,
    rf=rf,
    op_type='P'
)
# Analyze the performance
return_mean, return_std, sharpe_ratio = generate_performance_metrics(p_trades)
print(f"Mean Return (STD): {return_mean}% ({return_std}%)")
print(f"Sharpe Ratio: {sharpe_ratio}")
performance_data.append({'Ticker': stock_ticker, 
                         'Strategy': 'Long ATM Put', 
                         'Return Mean (%)': return_mean,
                         'Return STD (%)': return_std,
                         'Sharpe Ratio': sharpe_ratio})

# Run the strategy for LONG STRADDLE
straddle_trades = pd.merge(c_trades, p_trades, on='Entry Date', how='outer', suffixes=('_C', '_P'))
straddle_trades['Return'] = straddle_trades.apply(create_straddle_returns, axis=1)
# Analyze the performance
return_mean, return_std, sharpe_ratio = generate_performance_metrics(straddle_trades)
print(f"Mean Return (STD): {return_mean}% ({return_std}%)")
print(f"Sharpe Ratio: {sharpe_ratio}")
performance_data.append({'Ticker': stock_ticker, 
                         'Strategy': 'Long Straddle', 
                         'Return Mean (%)': return_mean,
                         'Return STD (%)': return_std,
                         'Sharpe Ratio': sharpe_ratio})

# Compare performance across strategies and underlyings
performance_df = pd.DataFrame(performance_data)
performance_df.to_csv("results/option_strategy_1.csv", index=False)

#===========================================================================================
# Strategy 1 (Long Low IV) for Several Tickers
#===========================================================================================

# Run Strategy 1 for a list of tickers
ticker_list = ['TSLA', 'NVDA', 'AMZN', 'GOOG', 'MSFT', 'CRWD', 'CRWV', 'PLTR', 'GLD', 'WMT', 'PFE', 'MRK', 'XOM', 'CVX']
start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()
performance_df = get_strategy_1_performance(
    client, 
    ticker_list, 
    start_date, 
    end_date, 
    lookback_window=63, 
    z_threshold=-1, 
    dte_target=30,  
    rf=0.0414
)
performance_df.to_csv("results/option_strategy_1_(3_month_lookback).csv", index=False)

# Calculate the mean return for the Long ATM Call strategy (weighted by number of trades)
performance_call = performance_df[performance_df['Strategy'] == 'Long ATM Call']
return_sum = performance_call['Return Mean (%)'] * performance_call['Num Trades']
mean_call_return = np.round(return_sum.sum() / performance_call['Num Trades'].sum(), 2)
print(f"Mean Return for Long ATM Call: {mean_call_return}%")
# Calculate the mean return for the Long ATM Put strategy (weighted by number of trades)
performance_put = performance_df[performance_df['Strategy'] == 'Long ATM Put']
return_sum = performance_put['Return Mean (%)'] * performance_put['Num Trades']
mean_put_return = np.round(return_sum.sum() / performance_put['Num Trades'].sum(), 2)
print(f"Mean Return for Long ATM Put: {mean_put_return}%")
# Calculate the mean return for the Long ATM Straddle strategy (weighted by number of trades)
performance_straddle = performance_df[performance_df['Strategy'] == 'Long Straddle']
return_sum = performance_straddle['Return Mean (%)'] * performance_straddle['Num Trades']
mean_straddle_return = np.round(return_sum.sum() / performance_straddle['Num Trades'].sum(), 2)
print(f"Mean Return for Long ATM Straddle: {mean_straddle_return}%")

#===========================================================================================
# Strategy 1 (Long Low IV) Performance Assessment Across Tickers
#===========================================================================================

# Strategy parameters
start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()
lookback_window = 126 # 6 months
z_threshold = -1
dte_target = 30

# Loop over each ticker and pull the trades that meet the specified threshold
trades = pd.DataFrame()
for stock_ticker in ticker_list:
    print(f"Fetching data for {stock_ticker}...")
    
    try:
        # Pull the relevant stock data
        data = get_stock_data(client, stock_ticker, start_date, end_date)
        time.sleep(24.2)
        
        # Pull the strike interval using near the money strikes
        spot_price = yf.Ticker(stock_ticker).fast_info.last_price
        strike_interval = get_strike_interval(client, stock_ticker, spot_price)   
    except:
        print(f"Failed to pull stock data for {stock_ticker}")
        continue
    
    # Skip the given underlying if there are less than 60 trading days of data
    if data.shape[0] < 60:
        continue
    # Skip if the strike interval could not be determined
    if np.isnan(strike_interval):
        continue
    
    # Calculate the 30-day DTE ATM IV for each date using call options
    data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='C')
    # Calculate the 30-day DTE ATM IV for each date using put options
    data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='P')
    
    # Run the strategy for CALLS
    c_trades = run_strategy_1(
        client, data, stock_ticker, 
        lookback_window=lookback_window, z_threshold=z_threshold, 
        dte_target=dte_target, strike_interval=strike_interval,
        rf=rf, op_type='C'
    )
    c_trades['Ticker'] = stock_ticker
    c_trades['Option Type'] = 'Call'
    
    # Run the strategy for PUTS
    p_trades = run_strategy_1(
        client, data, stock_ticker, 
        lookback_window=lookback_window, z_threshold=z_threshold, 
        dte_target=dte_target, strike_interval=strike_interval,
        rf=rf, op_type='P'
    )
    p_trades['Ticker'] = stock_ticker
    p_trades['Option Type'] = 'Put'
    
    # Add the trades to the dataframe of trades
    trades = pd.concat([trades, c_trades, p_trades], ignore_index=True)

trades.to_csv('results/strategy_1/option_strategy_1_trades_(6_month_lookback).csv', index=False)

# Assess the performance of across all call trades (not including weeks where only cash is held)
c_trades = trades[trades['Option Type'] == 'Call']
call_return_mean = np.round(c_trades['Return'].mean() * 100, 2)
call_return_std = np.round(c_trades['Return'].std() * 100, 2)
print(f"Long ATM Call Mean Return (STD): {call_return_mean}% ({call_return_std}%)")
# Assess the performance of across all put trades (not including weeks where only cash is held)
p_trades = trades[trades['Option Type'] == 'Put']
put_return_mean = np.round(p_trades['Return'].mean() * 100, 2)
put_return_std = np.round(p_trades['Return'].std() * 100, 2)
print(f"Long ATM Put Mean Return (STD): {put_return_mean}% ({put_return_std}%)")

# Performance by industry
industry_map = {item: key for key, values in ticker_dict.items() for item in values}
trades['Industry'] = trades['Ticker'].map(industry_map)
industry_performance = trades.groupby(['Industry', 'Option Type'])['Return'].agg(['mean', 'std'])
industry_performance['mean'] = np.round(industry_performance['mean'] * 100, 2)
industry_performance['std'] = np.round(industry_performance['std'] * 100, 2)
industry_performance['Sharpe Ratio'] = industry_performance['mean'] / industry_performance['std']
industry_performance = industry_performance.rename(columns={'mean': 'Return Mean (%)', 'std': 'Return STD (%)'})

# Define the start and end dates for the portfolios
# Decisions can only be made after the initial start date + the lookback period and before the end date - the DTE
start_date = (date.today() - timedelta(weeks=104) + timedelta(days=30*lookback_window/21)).isoformat()
end_date = (date.today() - timedelta(days=dte_target)).isoformat()

### Assess the performance of an EQUALLY WEIGHTED strategy ###
### (weekly decision dates so annualization uses 52 periods) ###
call_return_mean, call_return_std, call_sharpe = calculate_equal_weight_performance(trades, 'Call', start_date, end_date, rf, 52)
print(f"Long ATM Call (Equally Weighted Strategy)\n Mean Return: {call_return_mean}%\n STD: {call_return_std}%\n Sharpe Ratio: {call_sharpe}")
put_return_mean, put_return_std, put_sharpe = calculate_equal_weight_performance(trades, 'Put', start_date, end_date, rf, 52)
print(f"Long ATM Put (Equally Weighted Strategy)\n Mean Return: {put_return_mean}%\n STD: {put_return_std}%\n Sharpe Ratio: {put_sharpe}")

### Assess the performance of an EQUALLY WEIGHTED strategy by INDUSTRY (each industry is treatd as a its own fund) ###
### (weekly decision dates so annualization uses 52 periods) ###
call_industry_stats = calculate_equal_weight_industry_performance(trades, 'Call', start_date, end_date, rf, 52)
put_industry_stats = calculate_equal_weight_industry_performance(trades, 'Put', start_date, end_date, rf, 52)

### Assess the performance of a Z-SCORE WEIGHTED strategy ###
### (weekly decision dates so annualization uses 52 periods) ###
call_return_mean, call_return_std, call_sharpe = calculate_zscore_weight_performance(trades, 'Call', 'IV Z-Score', start_date, end_date, rf, 52)
print(f"Long ATM Call (Z-Score Weighted Strategy)\n Mean Return: {call_return_mean}%\n STD: {call_return_std}%\n Sharpe Ratio: {call_sharpe}")
put_return_mean, put_return_std, put_sharpe = calculate_zscore_weight_performance(trades, 'Put', 'IV Z-Score', start_date, end_date, rf, 52)
print(f"Long ATM Put (Z-Score Weighted Strategy)\n Mean Return: {put_return_mean}%\n STD: {put_return_std}%\n Sharpe Ratio: {put_sharpe}")

#===========================================================================================
# Strategy 1 (Long Low IV) Scanner
#===========================================================================================

ticker_list = [
    'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'TSLA', 'NFLX', 'AMD', 'CRWD', 'CRWV', # Big Tech
    'V', 'MA', 'PYPL', 'SOFI', 'COIN', 'AFRM', 'GPN', 'SQ', # FinTech
    'JPM', 'BAC', 'MS', 'C', # Banks
    'XOM', 'CVX', 'CAT', 'BA', 'GE', # Energy and Industrials
    'GM', 'F', 'DAL', 'AAL', 'UAL', # Automotive and Airlines
    'WMT', 'TGT', 'KO', 'PEP', 'PG', 'JNJ', 'MCD', 'SBUX', # Consumer
    'LMT', 'RTX', 'GD', 'NOC', 'PLTR', 'BAH' # Defense
]

# Calculate IV z-scores for the given list of tickers (calls)
scores = get_current_IV_z_scores(client, ticker_list, lookback_window=84, rf=0.0414, op_type='C')
scores = scores.sort_values(by='Ticker')
industry_map = {item: key for key, values in ticker_dict.items() for item in values}
scores['Industry'] = scores['Ticker'].map(industry_map)
today = date.today().isoformat()
scores.to_csv(f"results/IV_z_scores_(4_month_lookback)_{today}.csv", index=False)

#===========================================================================================
# Strategy 2: Volatility Risk Premium (Implied Volatility - Realized Volatility Spread)
#===========================================================================================

performance_data = []

# Strategy parameters
stock_ticker = 'TSLA'
lookback_window = 126 # 6 months
z_threshold = -1
dte_target = 30
strike_interval = 5

# Run the strategy for CALLS
c_trades = run_strategy_2(
    client, 
    data, 
    stock_ticker, 
    lookback_window=lookback_window, 
    z_threshold=z_threshold, 
    dte_target=dte_target, 
    strike_interval=strike_interval, 
    rf=rf, 
    op_type='C'
)
# Analyze the performance
return_mean, return_std, sharpe_ratio = generate_performance_metrics(c_trades)
print(f"Mean Return (STD): {return_mean}% ({return_std}%)")
print(f"Sharpe Ratio: {sharpe_ratio}")
performance_data.append({'Ticker': stock_ticker, 
                         'Strategy': 'Long ATM Call', 
                         'Return Mean (%)': return_mean,
                         'Return STD (%)': return_std,
                         'Sharpe Ratio': sharpe_ratio})

# Run the strategy for PUTS
p_trades = run_strategy_2(
    client,
    data, 
    stock_ticker, 
    lookback_window=lookback_window, 
    z_threshold=z_threshold, 
    dte_target=dte_target, 
    strike_interval=strike_interval,
    rf=rf,
    op_type='P'
)
# Analyze the performance
return_mean, return_std, sharpe_ratio = generate_performance_metrics(p_trades)
print(f"Mean Return (STD): {return_mean}% ({return_std}%)")
print(f"Sharpe Ratio: {sharpe_ratio}")
performance_data.append({'Ticker': stock_ticker, 
                         'Strategy': 'Long ATM Put', 
                         'Return Mean (%)': return_mean,
                         'Return STD (%)': return_std,
                         'Sharpe Ratio': sharpe_ratio})

# Run the strategy for LONG STRADDLE
straddle_trades = pd.merge(c_trades, p_trades, on='Entry Date', how='outer', suffixes=('_C', '_P'))
straddle_trades['Return'] = straddle_trades.apply(create_straddle_returns, axis=1)
# Analyze the performance
return_mean, return_std, sharpe_ratio = generate_performance_metrics(straddle_trades)
print(f"Mean Return (STD): {return_mean}% ({return_std}%)")
print(f"Sharpe Ratio: {sharpe_ratio}")
performance_data.append({'Ticker': stock_ticker, 
                         'Strategy': 'Long Straddle', 
                         'Return Mean (%)': return_mean,
                         'Return STD (%)': return_std,
                         'Sharpe Ratio': sharpe_ratio})

# Compare performance across strategies and underlyings
performance_df = pd.DataFrame(performance_data)
performance_df.to_csv("results/option_strategy_2.csv", index=False)

#===========================================================================================
# Strategy 2 (Volatility Risk Premium) for Several Tickers
#===========================================================================================

# Run Strategy 2 for a list of tickers
ticker_list = ['TSLA', 'NVDA', 'AMZN', 'GOOG', 'MSFT', 'CRWD', 'CRWV', 'PLTR', 'GLD', 'WMT', 'PFE', 'MRK', 'XOM', 'CVX']
start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()
performance_df = get_strategy_2_performance(
    client, 
    ticker_list, 
    start_date, 
    end_date, 
    lookback_window=63, 
    z_threshold=-1, 
    dte_target=30,  
    rf=0.0414
)
performance_df.to_csv("results/option_strategy_2_(3_month_lookback).csv", index=False)

# Calculate the mean return for the Long ATM Call strategy (weighted by number of trades)
performance_call = performance_df[performance_df['Strategy'] == 'Long ATM Call']
return_sum = performance_call['Return Mean (%)'] * performance_call['Num Trades']
mean_call_return = np.round(return_sum.sum() / performance_call['Num Trades'].sum(), 2)
print(f"Mean Return for Long ATM Call: {mean_call_return}%")
# Calculate the mean return for the Long ATM Put strategy (weighted by number of trades)
performance_put = performance_df[performance_df['Strategy'] == 'Long ATM Put']
return_sum = performance_put['Return Mean (%)'] * performance_put['Num Trades']
mean_put_return = np.round(return_sum.sum() / performance_put['Num Trades'].sum(), 2)
print(f"Mean Return for Long ATM Put: {mean_put_return}%")
# Calculate the mean return for the Long ATM Straddle strategy (weighted by number of trades)
performance_straddle = performance_df[performance_df['Strategy'] == 'Long Straddle']
return_sum = performance_straddle['Return Mean (%)'] * performance_straddle['Num Trades']
mean_straddle_return = np.round(return_sum.sum() / performance_straddle['Num Trades'].sum(), 2)
print(f"Mean Return for Long ATM Straddle: {mean_straddle_return}%")

#===========================================================================================
# Strategy 2 (Volatility Risk Premium) Performance Assessment Across Tickers
#===========================================================================================

# Strategy parameters
start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()
lookback_window = 63 # 3 months
z_threshold = -1
dte_target = 30

# Loop over each ticker and pull the trades that meet the specified threshold
trades = pd.DataFrame()
for stock_ticker in ticker_list:
    print(f"Fetching data for {stock_ticker}...")
    
    try:
        # Pull the relevant stock data
        data = get_stock_data(client, stock_ticker, start_date, end_date)
        
        # Pull the strike interval using near the money strikes
        spot_price = yf.Ticker(stock_ticker).fast_info.last_price
        strike_interval = get_strike_interval(client, stock_ticker, spot_price)       
    except:
        print(f"Failed to pull stock data for {stock_ticker}")
        continue
    
    # Skip the given underlying if there are less than 60 trading days of data
    if data.shape[0] < 60:
        continue
        
    # Calculate the 30-day DTE ATM IV for each date using call options
    data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='C')
    # Calculate the 30-day DTE ATM IV for each date using put options
    data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='P')
    
    # Run the strategy for CALLS
    c_trades = run_strategy_2(
        client, data, stock_ticker, 
        lookback_window=lookback_window, z_threshold=z_threshold, 
        dte_target=dte_target, strike_interval=strike_interval,
        rf=rf, op_type='C'
    )
    c_trades['Ticker'] = stock_ticker
    c_trades['Option Type'] = 'Call'
    # Run the strategy for PUTS
    p_trades = run_strategy_2(
        client, data, stock_ticker, 
        lookback_window=lookback_window, z_threshold=z_threshold, 
        dte_target=dte_target, strike_interval=strike_interval,
        rf=rf, op_type='P'
    )
    p_trades['Ticker'] = stock_ticker
    p_trades['Option Type'] = 'Put'
    
    # Add the trades to the dataframe of trades
    trades = pd.concat([trades, c_trades, p_trades], ignore_index=True)
   
trades.to_csv('results/option_strategy_2_trades.csv', index=False)

# Assess the performance of across all trades
c_trades = trades[trades['Option Type'] == 'Call']
call_return_mean = np.round(c_trades['Return'].mean() * 100, 2)
call_return_std = np.round(c_trades['Return'].std() * 100, 2)
print(f"Long ATM Call Mean Return (STD): {call_return_mean}% ({call_return_std}%)")
# Calculate the mean return for the Long ATM Put strategy (weighted by number of trades)
p_trades = trades[trades['Option Type'] == 'Put']
put_return_mean = np.round(p_trades['Return'].mean() * 100, 2)
put_return_std = np.round(p_trades['Return'].std() * 100, 2)
print(f"Long ATM Put Mean Return (STD): {put_return_mean}% ({put_return_std}%)")

# Performance by industry
industry_map = {item: key for key, values in ticker_dict.items() for item in values}
trades['Industry'] = trades['Ticker'].map(industry_map)
industry_performance = trades.groupby(['Industry', 'Option Type'])['Return'].agg(['mean', 'std'])
industry_performance['mean'] = np.round(industry_performance['mean'] * 100, 2)
industry_performance['std'] = np.round(industry_performance['std'] * 100, 2)
industry_performance = industry_performance.rename(columns={'mean': 'Return Mean (%)', 'std': 'Return STD (%)'})

### Assess the performance of an EQUALLY WEIGHTED strategy ###
equal_trades = trades.groupby(['Entry Date', 'Option Type'])['Return'].agg(['mean']).rename(columns={'mean': 'Return'}).reset_index()
# CALLS
call_return_mean = np.round(equal_trades[equal_trades['Option Type'] == 'Call']['Return'].mean() * 100, 2)
call_return_std = np.round(equal_trades[equal_trades['Option Type'] == 'Call']['Return'].std() * 100, 2)
print(f"Long ATM Call Mean Return (STD): {call_return_mean}% ({call_return_std}%)")
# PUTS
put_return_mean = np.round(equal_trades[equal_trades['Option Type'] == 'Put']['Return'].mean() * 100, 2)
put_return_std = np.round(equal_trades[equal_trades['Option Type'] == 'Put']['Return'].std() * 100, 2)
print(f"Long ATM Put Mean Return (STD): {put_return_mean}% ({put_return_std}%)")

### Assess the performance of Z-SCORE WEIGHTED strategy ###
def weighted_mean(group):
    weights = group['Spread Z-Score'] / group['Spread Z-Score'].sum()
    return pd.Series({'Return': np.average(group['Return'], weights=weights)})
z_weighted_trades = trades.groupby(['Entry Date', 'Option Type']).apply(weighted_mean).reset_index()
# CALLS
call_return_mean = np.round(z_weighted_trades[z_weighted_trades['Option Type'] == 'Call']['Return'].mean() * 100, 2)
call_return_std = np.round(z_weighted_trades[z_weighted_trades['Option Type'] == 'Call']['Return'].std() * 100, 2)
print(f"Long ATM Call Mean Return (STD): {call_return_mean}% ({call_return_std}%)")
# PUTS
put_return_mean = np.round(z_weighted_trades[z_weighted_trades['Option Type'] == 'Put']['Return'].mean() * 100, 2)
put_return_std = np.round(z_weighted_trades[z_weighted_trades['Option Type'] == 'Put']['Return'].std() * 100, 2)
print(f"Long ATM Put Mean Return (STD): {put_return_mean}% ({put_return_std}%)")

#===========================================================================================
# Strategy 2 (Volatility Risk Premium) Scanner
#===========================================================================================

ticker_list = [
    'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'TSLA', 'NFLX', 'AMD', 'CRWD', 'CRWV', # Big Tech
    'V', 'MA', 'PYPL', 'SOFI', 'COIN', 'AFRM', 'GPN', 'SQ', # FinTech
    'JPM', 'BAC', 'MS', 'C', # Banks
    'XOM', 'CVX', 'CAT', 'BA', 'GE', # Energy and Industrials
    'GM', 'F', 'DAL', 'AAL', 'UAL', # Automotive and Airlines
    'WMT', 'TGT', 'KO', 'PEP', 'PG', 'JNJ', 'MCD', 'SBUX', # Consumer
    'LMT', 'RTX', 'GD', 'NOC', 'PLTR', 'BAH' # Defense
]

# Calculate volatility risk premium z-scores for the given list of tickers (calls)
scores = get_current_spread_z_scores(client, ticker_list, lookback_window=63, rf=0.0414, op_type='C')
scores.to_csv("results/Volatility_Risk_Premium_z_scores_(3_month_lookback).csv", index=False)

#===========================================================================================
# Strategy 3: Vertical Credit Spread (Short High Delta and Long Low Delta)
#===========================================================================================

performance_data = []

# Strategy parameters
start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()
stock_ticker = 'TSLA'
lookback_window = 126 # 6 months

# Run the strategy for CALLS
c_trades = run_strategy_3(client, stock_ticker, start_date, end_date, target_delta=0.25, width_multiple=2, op_type='C', lookback_window=126)
# Analyze the performance
return_mean, return_std, sharpe_ratio = generate_performance_metrics(c_trades)
print(f"Mean Return (STD): {return_mean}% ({return_std}%)")
print(f"Sharpe Ratio: {sharpe_ratio}")
performance_data.append({'Ticker': stock_ticker, 
                         'Strategy': 'Long ATM Call', 
                         'Return Mean (%)': return_mean,
                         'Return STD (%)': return_std,
                         'Sharpe Ratio': sharpe_ratio})

# Run the strategy for PUTS
p_trades = run_strategy_3(client, stock_ticker, start_date, end_date, target_delta=0.25, width_multiple=2, op_type='P', lookback_window=126)
# Analyze the performance
return_mean, return_std, sharpe_ratio = generate_performance_metrics(p_trades)
print(f"Mean Return (STD): {return_mean}% ({return_std}%)")
print(f"Sharpe Ratio: {sharpe_ratio}")
performance_data.append({'Ticker': stock_ticker, 
                         'Strategy': 'Long ATM Put', 
                         'Return Mean (%)': return_mean,
                         'Return STD (%)': return_std,
                         'Sharpe Ratio': sharpe_ratio})

#===========================================================================================
# Strategy 3 (Vertical Credit Spread) Performance Assessment Across Tickers
#===========================================================================================

# Strategy parameters
start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()
lookback_window = 126 # 6 months
z_threshold = -1
dte_target = 30

# Loop over each ticker and pull the trades for  the vertical credit spread
trades = pd.DataFrame()
for stock_ticker in ticker_list:
    print(f"Pulling vertical credit spread trades for {stock_ticker}...")
    
    # Run the strategy for CALLS
    c_trades = run_strategy_3(client, stock_ticker, start_date, end_date, target_delta=0.25, width_multiple=2, op_type='C', lookback_window=126)
    c_trades['Ticker'] = stock_ticker
    time.sleep(12.1)
    
    # Run the strategy for PUTS
    p_trades = run_strategy_3(client, stock_ticker, start_date, end_date, target_delta=0.25, width_multiple=2, op_type='P', lookback_window=126)
    p_trades['Ticker'] = stock_ticker
    time.sleep(12.1)

    # Add the trades to the dataframe of trades
    trades = pd.concat([trades, c_trades, p_trades], ignore_index=True)
   
trades.to_csv('results/option_strategy_3_trades.csv', index=False)

# Assess the performance of across all trades
c_trades = trades[trades['Option Type'] == 'Call']
call_return_mean = np.round(c_trades['Return'].mean() * 100, 2)
call_return_std = np.round(c_trades['Return'].std() * 100, 2)
print(f"Call Vertical Credit Spread Mean Return (STD): {call_return_mean}% ({call_return_std}%)")
# Calculate the mean return for the Long ATM Put strategy (weighted by number of trades)
p_trades = trades[trades['Option Type'] == 'Put']
put_return_mean = np.round(p_trades['Return'].mean() * 100, 2)
put_return_std = np.round(p_trades['Return'].std() * 100, 2)
print(f"Put Vertical Credit Spread Mean Return (STD): {put_return_mean}% ({put_return_std}%)")

# Performance by industry
industry_map = {item: key for key, values in ticker_dict.items() for item in values}
trades['Industry'] = trades['Ticker'].map(industry_map)
industry_performance = trades.groupby(['Industry', 'Option Type'])['Return'].agg(['mean', 'std'])
industry_performance['ann_mean'] = np.round(industry_performance['mean'] * 52 * 100, 2)
industry_performance['ann_std'] = np.round(industry_performance['std'] * np.sqrt(52) * 100, 2)
industry_performance['mean'] = np.round(industry_performance['mean'] * 100, 2)
industry_performance['std'] = np.round(industry_performance['std'] * 100, 2)
industry_performance['Sharpe Ratio'] = industry_performance['ann_mean'] / industry_performance['ann_std']
industry_performance = industry_performance.rename(columns={'mean': 'Return Mean (%)', 'std': 'Return STD (%)', 'ann_mean': 'Annualized Return (%)', 'ann_std': 'Annualized STD (%)'})

### Assess the performance of an EQUALLY WEIGHTED strategy ###
equal_trades = trades.groupby(['Entry Date', 'Option Type'])['Return'].agg(['mean']).rename(columns={'mean': 'Return'}).reset_index()
# CALLS
call_return_mean = np.round(equal_trades[equal_trades['Option Type'] == 'Call']['Return'].mean() * 100, 2)
call_return_std = np.round(equal_trades[equal_trades['Option Type'] == 'Call']['Return'].std() * 100, 2)
print(f"Call Vertical Credit Spread Mean Return (STD): {call_return_mean}% ({call_return_std}%)")
annualized_mean = np.round(equal_trades[equal_trades['Option Type'] == 'Call']['Return'].mean() * 52 * 100, 2)
annualized_std = np.round(equal_trades[equal_trades['Option Type'] == 'Call']['Return'].std() * np.sqrt(52) * 100, 2)
print(f"Annualized Mean Return (STD): {annualized_mean}% ({annualized_std}%)")
# PUTS
put_return_mean = np.round(equal_trades[equal_trades['Option Type'] == 'Put']['Return'].mean() * 100, 2)
put_return_std = np.round(equal_trades[equal_trades['Option Type'] == 'Put']['Return'].std() * 100, 2)
print(f"Put Vertical Credit Spread Mean Return (STD): {put_return_mean}% ({put_return_std}%)")
annualized_mean = np.round(equal_trades[equal_trades['Option Type'] == 'Put']['Return'].mean() * 52 * 100, 2)
annualized_std = np.round(equal_trades[equal_trades['Option Type'] == 'Put']['Return'].std() * np.sqrt(52) * 100, 2)
print(f"Annualized Mean Return (STD): {annualized_mean}% ({annualized_std}%)")

#===========================================================================================
# Strategy 4 (Long Low IV and Low P/E Ratio) Performance Assessment Across Tickers
#===========================================================================================

# Strategy parameters
start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()
iv_lookback_window=126 # 6 months
pe_lookback_window=252 # 12 months
dte_target = 30

# Loop over each ticker and pull the trades that meet the specified threshold
trades = pd.DataFrame()
for stock_ticker in ticker_list:
    print(f"Fetching data for {stock_ticker}...")
    
    try:
        # Pull the relevant stock data
        data = get_stock_data(client, stock_ticker, start_date, end_date)
        time.sleep(24.2)
        
        # Pull the strike interval using near the money strikes
        spot_price = yf.Ticker(stock_ticker).fast_info.last_price
        strike_interval = get_strike_interval(client, stock_ticker, spot_price)   
    except:
        print(f"Failed to pull stock data for {stock_ticker}")
        continue
    
    # Skip the given underlying if there are less than 60 trading days of data
    if data.shape[0] < 60:
        continue
    # Skip if the strike interval could not be determined
    if np.isnan(strike_interval):
        continue
    
    # Calculate the 30-day DTE ATM IV for each date using call options
    data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='C')
    # Calculate the 30-day DTE ATM IV for each date using put options
    data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='P')
    
    # Run the strategy for CALLS
    c_trades = run_strategy_4(
        client, data, stock_ticker, 
        iv_lookback_window=126, pe_lookback_window=252,
        iv_z_threshold=-1, pe_z_threshold=-1, 
        dte_target=30, strike_interval=1, 
        rf=0.0414, op_type='C'
    )
    c_trades['Ticker'] = stock_ticker
    c_trades['Option Type'] = 'Call'
    
    # Run the strategy for PUTS
    p_trades = run_strategy_4(
        client, data, stock_ticker, 
        iv_lookback_window=126, pe_lookback_window=252,
        iv_z_threshold=-1, pe_z_threshold=-1, 
        dte_target=30, strike_interval=1, 
        rf=0.0414, op_type='P'
    )
    p_trades['Ticker'] = stock_ticker
    p_trades['Option Type'] = 'Put'
    
    # Add the trades to the dataframe of trades
    trades = pd.concat([trades, c_trades, p_trades], ignore_index=True)

trades.to_csv('results/strategy_4/option_strategy_4_trades_(6_month_IV_12_month_PE_lookback).csv', index=False)

# Assess the performance of across all call trades (not including weeks where only cash is held)
c_trades = trades[trades['Option Type'] == 'Call']
call_return_mean = np.round(c_trades['Return'].mean() * 100, 2)
call_return_std = np.round(c_trades['Return'].std() * 100, 2)
print(f"Long ATM Call Mean Return (STD): {call_return_mean}% ({call_return_std}%)")
# Assess the performance of across all put trades (not including weeks where only cash is held)
p_trades = trades[trades['Option Type'] == 'Put']
put_return_mean = np.round(p_trades['Return'].mean() * 100, 2)
put_return_std = np.round(p_trades['Return'].std() * 100, 2)
print(f"Long ATM Put Mean Return (STD): {put_return_mean}% ({put_return_std}%)")

# Performance by industry
industry_map = {item: key for key, values in ticker_dict.items() for item in values}
trades['Industry'] = trades['Ticker'].map(industry_map)
industry_performance = trades.groupby(['Industry', 'Option Type'])['Return'].agg(['mean', 'std'])
industry_performance['mean'] = np.round(industry_performance['mean'] * 100, 2)
industry_performance['std'] = np.round(industry_performance['std'] * 100, 2)
industry_performance['Sharpe Ratio'] = industry_performance['mean'] / industry_performance['std']
industry_performance = industry_performance.rename(columns={'mean': 'Return Mean (%)', 'std': 'Return STD (%)'})

# Define the start and end dates for the portfolios
# Decisions can only be made after the initial start date + the lookback period and before the end date - the DTE
start_date = (date.today() - timedelta(weeks=104) + timedelta(days=30*min(iv_lookback_window, pe_lookback_window)/21)).isoformat()
end_date = (date.today() - timedelta(days=dte_target)).isoformat()

### Assess the performance of an EQUALLY WEIGHTED strategy ###
### (weekly decision dates so annualization uses 52 periods) ###
call_return_mean, call_return_std, call_sharpe = calculate_equal_weight_performance(trades, 'Call', start_date, end_date, rf, 52)
print(f"Long ATM Call (Equally Weighted Strategy)\n Mean Return: {call_return_mean}%\n STD: {call_return_std}%\n Sharpe Ratio: {call_sharpe}")
put_return_mean, put_return_std, put_sharpe = calculate_equal_weight_performance(trades, 'Put', start_date, end_date, rf, 52)
print(f"Long ATM Put (Equally Weighted Strategy)\n Mean Return: {put_return_mean}%\n STD: {put_return_std}%\n Sharpe Ratio: {put_sharpe}")

### Assess the performance of an EQUALLY WEIGHTED strategy by INDUSTRY (each industry is treatd as a its own fund) ###
### (weekly decision dates so annualization uses 52 periods) ###
call_industry_stats = calculate_equal_weight_industry_performance(trades, 'Call', start_date, end_date, rf, 52)
put_industry_stats = calculate_equal_weight_industry_performance(trades, 'Put', start_date, end_date, rf, 52)

### Assess the performance of a Z-SCORE WEIGHTED strategy ###
### (weekly decision dates so annualization uses 52 periods) ###
call_return_mean, call_return_std, call_sharpe = calculate_zscore_weight_performance(trades, 'Call', 'IV Z-Score', start_date, end_date, rf, 52)
print(f"Long ATM Call (Z-Score Weighted Strategy)\n Mean Return: {call_return_mean}%\n STD: {call_return_std}%\n Sharpe Ratio: {call_sharpe}")
put_return_mean, put_return_std, put_sharpe = calculate_zscore_weight_performance(trades, 'Put', 'IV Z-Score', start_date, end_date, rf, 52)
print(f"Long ATM Put (Z-Score Weighted Strategy)\n Mean Return: {put_return_mean}%\n STD: {put_return_std}%\n Sharpe Ratio: {put_sharpe}")

#===========================================================================================
# Strategy 4 (Long Low IV and P/E Ratio) Scanner
#===========================================================================================

ticker_list = [
    'AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'TSLA', 'NFLX', 'AMD', 'CRWD', 'CRWV', # Big Tech
    'V', 'MA', 'PYPL', 'SOFI', 'COIN', 'AFRM', 'GPN', 'SQ', # FinTech
    'JPM', 'BAC', 'MS', 'C', # Banks
    'XOM', 'CVX', 'CAT', 'BA', 'GE', # Energy and Industrials
    'GM', 'F', 'DAL', 'AAL', 'UAL', # Automotive and Airlines
    'WMT', 'TGT', 'KO', 'PEP', 'PG', 'JNJ', 'MCD', 'SBUX', # Consumer
    'LMT', 'RTX', 'GD', 'NOC', 'PLTR', 'BAH' # Defense
]

# Calculate IV z-scores for the given list of tickers (calls)
scores = get_current_IV_z_scores(client, ticker_list, lookback_window=84, rf=0.0414, op_type='C')
scores = scores.sort_values(by='Ticker')
industry_map = {item: key for key, values in ticker_dict.items() for item in values}
scores['Industry'] = scores['Ticker'].map(industry_map)
today = date.today().isoformat()
scores.to_csv(f"results/IV_z_scores_(4_month_lookback)_{today}.csv", index=False)

# Calculate P/E ratio and P/E ratio z-scores for the given list of tickers
pe_scores = get_current_pe_z_scores(client, ticker_list, lookback_window=104)
pe_scores = pe_scores.sort_values(by='Ticker')
pe_scores['Industry'] = pe_scores['Ticker'].map(industry_map)

# Join the IV z-scores with the P/E ratio z-scores
scores = pd.merge(scores, pe_scores, on=['Ticker', 'Industry'], how='outer', suffixes=('_iv', '_pe'))
scores['Price_iv'] = scores['Price_iv'].fillna(scores['Price_pe'])
scores['Reference Date_iv'] = scores['Reference Date_iv'].fillna(scores['Reference Date_pe'])
scores = scores.rename(columns={'Price_iv': 'Price', 'Reference Date_iv': 'Reference Date'})
scores = scores.drop(columns=['Price_pe', 'Reference Date_pe'])

scores.to_csv(f"results/IV_PE_z_scores_(4_month_IV_12_month_PE_lookback)_{today}.csv", index=False)

#===========================================================================================
# Strategy 5 (Long Low IV and Time-Series Momentum) Performance Assessment Across Tickers
#===========================================================================================

# Strategy parameters
start_date = (date.today() - timedelta(weeks=104)).isoformat()
end_date = date.today().isoformat()
iv_lookback_window=126 # 6 months
mom_lookback_window=63 # 3 months
dte_target = 30

# Loop over each ticker and pull the trades that meet the specified threshold
trades = pd.DataFrame()
for stock_ticker in ticker_list:
    print(f"Fetching data for {stock_ticker}...")
    
    try:
        # Pull the relevant stock data
        data = get_stock_data(client, stock_ticker, start_date, end_date)
        time.sleep(24.2)
        
        # Pull the strike interval using near the money strikes
        spot_price = yf.Ticker(stock_ticker).fast_info.last_price
        strike_interval = get_strike_interval(client, stock_ticker, spot_price)   
    except:
        print(f"Failed to pull stock data for {stock_ticker}")
        continue
    
    # Skip the given underlying if there are less than 60 trading days of data
    if data.shape[0] < 60:
        continue
    # Skip if the strike interval could not be determined
    if np.isnan(strike_interval):
        continue
    
    # Calculate the 30-day DTE ATM IV for each date using call options
    data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='C')
    # Calculate the 30-day DTE ATM IV for each date using put options
    data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='P')
    
    # Run the strategy for CALLS
    c_trades = run_strategy_5(
            client, data, stock_ticker, 
            iv_lookback_window=126, mom_lookback_window=126, 
            iv_z_threshold=-0.75, mom_t_threshold=0.75, 
            dte_target=30, strike_interval=1, 
            rf=0.0414, op_type='C'
    )
    c_trades['Ticker'] = stock_ticker
    c_trades['Option Type'] = 'Call'
    
    # Run the strategy for PUTS
    p_trades = run_strategy_5(
            client, data, stock_ticker, 
            iv_lookback_window=126, mom_lookback_window=126, 
            iv_z_threshold=-0.75, mom_t_threshold=0.75, 
            dte_target=30, strike_interval=1, 
            rf=0.0414, op_type='P'
    )
    p_trades['Ticker'] = stock_ticker
    p_trades['Option Type'] = 'Put'
    
    # Add the trades to the dataframe of trades
    trades = pd.concat([trades, c_trades, p_trades], ignore_index=True)

trades.to_csv('results/strategy_5/option_strategy_5_trades_(6_month_IV_6_month_MOM_lookback).csv', index=False)

# Assess the performance of across all call trades (not including weeks where only cash is held)
c_trades = trades[trades['Option Type'] == 'Call']
call_return_mean = np.round(c_trades['Return'].mean() * 100, 2)
call_return_std = np.round(c_trades['Return'].std() * 100, 2)
print(f"Long ATM Call Mean Return (STD): {call_return_mean}% ({call_return_std}%)")
# Assess the performance of across all put trades (not including weeks where only cash is held)
p_trades = trades[trades['Option Type'] == 'Put']
put_return_mean = np.round(p_trades['Return'].mean() * 100, 2)
put_return_std = np.round(p_trades['Return'].std() * 100, 2)
print(f"Long ATM Put Mean Return (STD): {put_return_mean}% ({put_return_std}%)")

# Performance by industry
industry_map = {item: key for key, values in ticker_dict.items() for item in values}
trades['Industry'] = trades['Ticker'].map(industry_map)
industry_performance = trades.groupby(['Industry', 'Option Type'])['Return'].agg(['mean', 'std'])
industry_performance['mean'] = np.round(industry_performance['mean'] * 100, 2)
industry_performance['std'] = np.round(industry_performance['std'] * 100, 2)
industry_performance['Sharpe Ratio'] = industry_performance['mean'] / industry_performance['std']
industry_performance = industry_performance.rename(columns={'mean': 'Return Mean (%)', 'std': 'Return STD (%)'})

# Define the start and end dates for the portfolios
# Decisions can only be made after the initial start date + the lookback period and before the end date - the DTE
start_date = (date.today() - timedelta(weeks=104) + timedelta(days=30*min(iv_lookback_window, mom_lookback_window)/21)).isoformat()
end_date = (date.today() - timedelta(days=dte_target)).isoformat()

### Assess the performance of an EQUALLY WEIGHTED strategy ###
### (weekly decision dates so annualization uses 52 periods) ###
call_return_mean, call_return_std, call_sharpe = calculate_equal_weight_performance(trades, 'Call', start_date, end_date, rf, 52)
print(f"Long ATM Call (Equally Weighted Strategy)\n Mean Return: {call_return_mean}%\n STD: {call_return_std}%\n Sharpe Ratio: {call_sharpe}")
put_return_mean, put_return_std, put_sharpe = calculate_equal_weight_performance(trades, 'Put', start_date, end_date, rf, 52)
print(f"Long ATM Put (Equally Weighted Strategy)\n Mean Return: {put_return_mean}%\n STD: {put_return_std}%\n Sharpe Ratio: {put_sharpe}")

### Assess the performance of an EQUALLY WEIGHTED strategy by INDUSTRY (each industry is treatd as a its own fund) ###
### (weekly decision dates so annualization uses 52 periods) ###
call_industry_stats = calculate_equal_weight_industry_performance(trades, 'Call', start_date, end_date, rf, 52)
put_industry_stats = calculate_equal_weight_industry_performance(trades, 'Put', start_date, end_date, rf, 52)

### Assess the performance of a Z-SCORE WEIGHTED strategy ###
### (weekly decision dates so annualization uses 52 periods) ###
call_return_mean, call_return_std, call_sharpe = calculate_zscore_weight_performance(trades, 'Call', 'IV Z-Score', start_date, end_date, rf, 52)
print(f"Long ATM Call (Z-Score Weighted Strategy)\n Mean Return: {call_return_mean}%\n STD: {call_return_std}%\n Sharpe Ratio: {call_sharpe}")
put_return_mean, put_return_std, put_sharpe = calculate_zscore_weight_performance(trades, 'Put', 'IV Z-Score', start_date, end_date, rf, 52)
print(f"Long ATM Put (Z-Score Weighted Strategy)\n Mean Return: {put_return_mean}%\n STD: {put_return_std}%\n Sharpe Ratio: {put_sharpe}")

#===========================================================================================
# Strategy 6 (Long Low IV and Cross-Sectional Momentum) Performance Assessment Across Tickers
#===========================================================================================

