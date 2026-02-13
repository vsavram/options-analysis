#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Options Strategy Functions
"""

import pandas as pd
import numpy as np
from datetime import timedelta
import yfinance as yf
from py_vollib.black_scholes import black_scholes
from tqdm import tqdm
import time

from stock_helpers import get_stock_data
from options_backtesting_helpers import (
    build_option_ticker, 
    get_strike_interval, 
    create_straddle_returns, 
    get_strike_by_delta, 
    calculate_historical_pe
)
from volatility_helpers import calculate_realized_vol, interpolate_ATM_IV, create_ATM_IV_column
from option_performance_helpers import generate_performance_metrics

#===========================================================================================
# Function to run Strategy 1 (Long Low IV)
#===========================================================================================
def run_strategy_1(client, data, stock_ticker, lookback_window=126, z_threshold=-1, dte_target=30, strike_interval=1, rf=0.0414, op_type='C'):
    """
    Strategy 1: Long Low Implied Volatility
    Enter long position when the IV is historically low (z-score < threshold).
    """
    
    # Calculate rolling stats for IV
    if op_type + '_IV_z' not in data.columns:
        rolling = data[op_type + '_ATM_IV'].rolling(window=lookback_window, min_periods=round(0.75 * lookback_window))
        data[op_type + '_IV_mean'] = rolling.mean()
        data[op_type + '_IV_std'] = rolling.std()
        data[op_type + '_IV_z'] = (data[op_type + '_ATM_IV'] - data[op_type + '_IV_mean']) / data[op_type + '_IV_std']

    # Remove rows with missing values
    data = data.dropna()
    if data.empty:
        print(f"Skipping {stock_ticker}: Not enough data to calculate z-scores.")
        return pd.DataFrame()
    
    # Use unadjusted close if available, else standard close
    price_col = 'unadjusted_close' if 'unadjusted_close' in data.columns else 'close'
    
    # Define the decision dates (days when deciding to enter trades)
    try:
        data.index = pd.to_datetime(data.index)
        start_date = data[data.index.dayofweek == 2].index[0]
        end_date = data[data.index.dayofweek == 2].index[-1]
        decision_dates = pd.date_range(start=start_date, end=end_date, freq='W-WED')
        final_date = data.index[-1]
    except:
        print(f"Skipping {stock_ticker}: Not enough decision dates to place trades.")
        return pd.DataFrame()

    trades = []
    
    # Trade Execution
    for entry_date in tqdm(decision_dates):
        # Handle non-trading days and select closest trading day
        if entry_date not in data.index:
            entry_date = data.index.asof(entry_date)
        
        # Pull the data for the given entry date
        row = data.loc[entry_date]
            
        # Check if IV meets the z-score threshold
        if row[op_type + '_IV_z'] < z_threshold:
            # Define the expiration date
            exp_date = entry_date + timedelta(days=dte_target)
            
            if exp_date > final_date: 
                continue
            
            # Handle non-trading days and select closest trading day
            if exp_date not in data.index:
                exp_date = data.index.asof(exp_date)
            
            # Calculate entry details
            spot_price = row[price_col]
            iv_entry = row[op_type + '_ATM_IV']
            strike = round(spot_price / strike_interval) * strike_interval
            # Specify a second strike if the first strike cannot be found
            if strike > spot_price:
                secondary_strike = strike - strike_interval
            else:
                secondary_strike = strike + strike_interval   
            candidates = [strike, secondary_strike]
            
            option_price = None
            
            # Pull the actual market price (entry price)
            for k in candidates:
                # Pull the actual market price (entry price)
                option_ticker = build_option_ticker(stock_ticker, exp_date.strftime('%Y-%m-%d'), op_type, k)
                
                # Query Massive for the specific date's data
                trade_aggs = client.get_aggs(
                    ticker=option_ticker,
                    multiplier=1,
                    timespan='day',
                    from_=entry_date.strftime('%Y-%m-%d'),
                    to=entry_date.strftime('%Y-%m-%d')
                )
                
                if trade_aggs:
                    option_price = trade_aggs[0].close
                    strike = k
                    break
                
            if option_price is None:
                # Estimate the option price using the Black-Scholes model
                print(f"Warning: No trades for {option_ticker} on {entry_date.date()}. Using Black-Scholes.")
                t_years = (exp_date - entry_date).days / 365.25
                try:
                    option_price = black_scholes(op_type.lower(), spot_price, strike, t_years, rf, iv_entry) 
                except:
                    print("API Error fetching price")
                    continue
            
            # Pull the spot price of the stock at expiration
            final_spot = data.loc[exp_date]['close']
            
            # Calculate the return
            if op_type == 'C':
                intrinsic_value = max(0, final_spot - strike)
            else:
                intrinsic_value = max(0, strike - final_spot)
            option_payoff = intrinsic_value - option_price
            option_return = option_payoff / option_price
            
            # Log the trade
            trades.append({
                'Entry Date': entry_date,
                'Expiration Date': exp_date,
                'Stock Price': spot_price,
                'Strike': strike,
                'IV Entry': iv_entry,
                'IV Z-Score': row[op_type + '_IV_z'],
                'Cost': option_price,
                'Exit Spot': final_spot,
                'Exit Value': intrinsic_value,
                'Dollar Payoff': option_payoff,
                'Return': option_return
            })
    
    trades = pd.DataFrame(trades)
    return trades

#===========================================================================================
# Function to run Strategy 1 (Long Low IV) for a list of tickers
#===========================================================================================
def get_strategy_1_performance(client, ticker_list, start_date, end_date, lookback_window=126, z_threshold=-1, dte_target=30, rf=0.0414):
    """
    Strategy 1: Long Low Implied Volatility
    Run Strategy 1 for a list of tickers and return performance metrics.
    """
    
    performance_data = []
    
    # Loop through each ticker
    for stock_ticker in ticker_list:
        # Pull the relevant stock data
        data = get_stock_data(client, stock_ticker, start_date, end_date)
        
        # Pull the strike interval using near the money strikes
        spot_price = yf.Ticker(stock_ticker).fast_info.last_price
        strike_interval = get_strike_interval(client, stock_ticker, spot_price)       
    
        # Calculate the 30-day DTE ATM IV for each date using call options
        print(f"Fetching Call Option ATM IV for {stock_ticker}...")
        data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='C')
        # Calculate the 30-day DTE ATM IV for each date using put options
        print(f"Fetching Put Option ATM IV for {stock_ticker}...")
        data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='P')
        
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
        # Pull the performance metrics
        if not c_trades.empty:
            return_mean, return_std, sharpe_ratio = generate_performance_metrics(c_trades)
            performance_data.append({'Ticker': stock_ticker, 'Strategy': 'Long ATM Call', 
                                     'Return Mean (%)': return_mean, 'Return STD (%)': return_std, 
                                     'Sharpe Ratio': sharpe_ratio, 'Num Trades': len(c_trades)})
        else:
            performance_data.append({'Ticker': stock_ticker, 'Strategy': 'Long ATM Call', 
                                     'Return Mean (%)': np.nan, 'Return STD (%)': np.nan, 
                                     'Sharpe Ratio': np.nan, 'Num Trades': 0})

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
        # Pull the performance metrics
        if not p_trades.empty:
            return_mean, return_std, sharpe_ratio = generate_performance_metrics(p_trades)
            performance_data.append({'Ticker': stock_ticker, 'Strategy': 'Long ATM Put', 
                                     'Return Mean (%)': return_mean, 'Return STD (%)': return_std, 
                                     'Sharpe Ratio': sharpe_ratio, 'Num Trades': len(p_trades)})
        else:
            performance_data.append({'Ticker': stock_ticker, 'Strategy': 'Long ATM Put', 
                                     'Return Mean (%)': np.nan, 'Return STD (%)': np.nan, 
                                     'Sharpe Ratio': np.nan, 'Num Trades': 0})

        # Run the strategy for LONG STRADDLE
        if not c_trades.empty and not p_trades.empty:
            straddle_trades = pd.merge(c_trades, p_trades, on='Entry Date', how='outer', suffixes=('_C', '_P'))
            straddle_trades['Return'] = straddle_trades.apply(create_straddle_returns, axis=1)
            # Pull the performance metrics
            return_mean, return_std, sharpe_ratio = generate_performance_metrics(straddle_trades)
            performance_data.append({
                'Ticker': stock_ticker, 'Strategy': 'Long Straddle', 
                'Return Mean (%)': return_mean, 'Return STD (%)': return_std, 
                'Sharpe Ratio': sharpe_ratio, 'Num Trades': len(straddle_trades)})
        else:
            performance_data.append({
                    'Ticker': stock_ticker, 'Strategy': 'Long Straddle', 
                    'Return Mean (%)': np.nan, 'Return STD (%)': np.nan, 
                    'Sharpe Ratio': np.nan,'Num Trades': 0
                })

    performance_df = pd.DataFrame(performance_data)
    return performance_df
    
#===========================================================================================
# Function to run the cross-sectional version of Strategy 1 (Long Low IV)
# Long low IV and short high IV
#===========================================================================================
def run_cross_seciontal_strategy_1(client, tickers, start_date, end_date, lookback=126, top_n=3):
    """
    Relative Value Volatility
    Every Wednesday, Buy Straddles on the 'top_n' tickers with the lowest IV Z-Score.
    """
    
    # 1. PRE-CALCULATE ALL Z-SCORES (Batch Processing)
    # We build a single DataFrame where index=Date, columns=Tickers, values=Z-Score
    print("Pre-calculating Z-Scores for universe...")
    z_score_matrix = pd.DataFrame()
    price_matrix = pd.DataFrame() # Store close prices for sizing
    
    # Store clean dataframes for each ticker to access later
    ticker_data = {} 
    
    for t in tqdm(tickers):
        try:
            # Fetch & Calc IV
            df = get_stock_data(client, t, start_date, end_date)
            # Auto-detect interval (simplified for speed here)
            curr_price = df.iloc[-1]['close']
            interval = get_strike_interval(client, t, curr_price)
            
            df = create_ATM_IV_column(client, t, df, dte=30, strike_interval=interval, option_type='C')
            df['C_ATM_IV'] = df['C_ATM_IV'].ffill()
            
            # Calc Z-Score
            rolling = df['C_ATM_IV'].rolling(window=lookback, min_periods=1)
            df['z_score'] = (df['C_ATM_IV'] - rolling.mean()) / rolling.std()
            
            # Store
            z_score_matrix[t] = df['z_score']
            price_matrix[t] = df['close']
            ticker_data[t] = df # Save full data for trade execution
            
        except Exception:
            continue
            
    # 2. RUN WEEKLY REBALANCE
    decision_dates = pd.date_range(start=start_date, end=end_date, freq='W-WED')
    portfolio_trades = []
    
    print("Running Portfolio Rebalance...")
    for rebalance_date in tqdm(decision_dates):
        
        # Handle valid trading days
        if rebalance_date not in z_score_matrix.index:
            rebalance_date = z_score_matrix.index.asof(rebalance_date)
        if pd.isna(rebalance_date): continue
            
        # A. RANKING STEP
        # Get Z-scores for this specific day
        day_scores = z_score_matrix.loc[rebalance_date]
        
        # Sort and pick the cheapest 'top_n'
        # We drop NaNs (tickers with missing data that day)
        cheapest_tickers = day_scores.dropna().sort_values(ascending=True).head(top_n).index.tolist()
        
        # B. EXECUTION STEP
        for t in cheapest_tickers:
            row = ticker_data[t].loc[rebalance_date]
            
            # --- ENTER TRADE LOGIC (Same as Strategy 1) ---
            # (Buy Straddle on Ticker 't')
            # ... [Insert your trade execution code here] ...
            
            # Log it
            portfolio_trades.append({
                'Date': rebalance_date,
                'Ticker': t,
                'Z-Score': day_scores[t],
                'Type': 'Long_Cheap_Vol'
                # ... other trade metrics
            })
            
    return pd.DataFrame(portfolio_trades)

#===========================================================================================
# Function to run Strategy 2 (Volatility Risk Premium)
#===========================================================================================
def run_strategy_2(client, data, stock_ticker, lookback_window=126, z_threshold=-1, dte_target=30, strike_interval=1, rf=0.0414, op_type='C'):
    """
    Strategy 2: Long Volatility Risk Premium (IV - RV Spread)
    Enter long position when the volatility risk premium is historically low (z-score < threshold).
    """

    # Calculate the realized volatility using a 30-day rolling window
    if 'realized_volatility' not in data.columns:
        data = calculate_realized_vol(data, window=30)
        
    # Calculate the spread (IV - RV)
    data['vol_spread'] = data[op_type + '_ATM_IV'] - data['realized_volatility']

    # Calculate rolling stats for the spread
    if 'spread_z' not in data.columns:
        rolling = data['vol_spread'].rolling(window=lookback_window, min_periods=round(0.75 * lookback_window))
        data['spread_mean'] = rolling.mean()
        data['spread_std'] = rolling.std()
        data['spread_z'] = (data['vol_spread'] - data['spread_mean']) / data['spread_std']
        
    # Remove rows with missing values
    data = data.dropna()
    if data.empty:
        print(f"Skipping {stock_ticker}: Not enough data to calculate z-scores.")
        return pd.DataFrame()
    
    # Use unadjusted close if available, else standard close
    price_col = 'unadjusted_close' if 'unadjusted_close' in data.columns else 'close'
    
    # Define the decision dates (days when deciding to enter trades)
    try:
        data.index = pd.to_datetime(data.index)
        start_date = data[data.index.dayofweek == 2].index[0]
        end_date = data[data.index.dayofweek == 2].index[-1]
        decision_dates = pd.date_range(start=start_date, end=end_date, freq='W-WED')
        final_date = data.index[-1]
    except:
        print(f"Skipping {stock_ticker}: Not enough decision dates to place trades.")
        return pd.DataFrame()

    trades = []
    
    # Trade Execution
    for entry_date in tqdm(decision_dates):
        # Handle non-trading days and select closest trading day
        if entry_date not in data.index:
            entry_date = data.index.asof(entry_date)
        
        # Pull the data for the given entry date
        row = data.loc[entry_date]
            
        # Check if the volatility spread meets the z-score threshold
        if row['spread_z'] < z_threshold:
            # Define the expiration date
            exp_date = entry_date + timedelta(days=dte_target)
            
            if exp_date > final_date: 
                continue
            
            # Handle non-trading days and select closest trading day
            if exp_date not in data.index:
                exp_date = data.index.asof(exp_date)
            
            # Calculate entry details
            spot_price = row[price_col]
            iv_entry = row[op_type + '_ATM_IV']
            rv_entry = row['realized_volatility']
            strike = round(spot_price / strike_interval) * strike_interval
            # Specify a second strike if the first strike cannot be found
            if strike > spot_price:
                secondary_strike = strike - strike_interval
            else:
                secondary_strike = strike + strike_interval   
            candidates = [strike, secondary_strike]
            
            option_price = None
            
            # Pull the actual market price (entry price)
            for k in candidates:
                # Pull the actual market price (entry price)
                option_ticker = build_option_ticker(stock_ticker, exp_date.strftime('%Y-%m-%d'), op_type, k)
                
                # Query Massive for the specific date's data
                trade_aggs = client.get_aggs(
                    ticker=option_ticker,
                    multiplier=1,
                    timespan='day',
                    from_=entry_date.strftime('%Y-%m-%d'),
                    to=entry_date.strftime('%Y-%m-%d')
                )
                
                if trade_aggs:
                    option_price = trade_aggs[0].close
                    strike = k
                    break
                
            if option_price is None:
                # Estimate the option price using the Black-Scholes model
                print(f"Warning: No trades for {option_ticker} on {entry_date.date()}. Using Black-Scholes.")
                t_years = (exp_date - entry_date).days / 365.25
                try:
                    option_price = black_scholes(op_type.lower(), spot_price, strike, t_years, rf, iv_entry) 
                except:
                    print("API Error fetching price")
                    continue
            
            # Pull the spot price of the stock at expiration
            final_spot = data.loc[exp_date]['close']
            
            # Calculate the return
            if op_type == 'C':
                intrinsic_value = max(0, final_spot - strike)
            else:
                intrinsic_value = max(0, strike - final_spot)
            option_payoff = intrinsic_value - option_price
            option_return = option_payoff / option_price
            
            # Log the trade
            trades.append({
                'Entry Date': entry_date,
                'Expiration Date': exp_date,
                'Stock Price': spot_price,
                'Strike': strike,
                'IV Entry': iv_entry,
                'RV Entry': rv_entry,
                'Spread': row['vol_spread'],
                'Spread Z-Score': row['spread_z'],
                'Cost': option_price,
                'Exit Spot': final_spot,
                'Exit Value': intrinsic_value,
                'Dollar Payoff': option_payoff,
                'Return': option_return
            })
    
    trades = pd.DataFrame(trades)
    return trades

#===========================================================================================
# Function to run Strategy 2 (Volatility Risk Premium) for a list of tickers
#===========================================================================================
def get_strategy_2_performance(client, ticker_list, start_date, end_date, lookback_window=126, z_threshold=-1, dte_target=30, rf=0.0414):
    """
    Strategy 2: Long Low Volatility Risk Premium
    Run Strategy 2 for a list of tickers and return performance metrics.
    """
    
    performance_data = []
    
    # Loop through each ticker
    for stock_ticker in ticker_list:
        # Pull the relevant stock data
        data = get_stock_data(client, stock_ticker, start_date, end_date)
        
        # Calculate the realized volatility using a 30-day rolling window
        data = calculate_realized_vol(data, window=30)
        
        # Pull the strike interval using near the money strikes
        spot_price = yf.Ticker(stock_ticker).fast_info.last_price
        strike_interval = get_strike_interval(client, stock_ticker, spot_price)       
    
        # Calculate the 30-day DTE ATM IV for each date using call options
        print(f"Fetching Call Option ATM IV for {stock_ticker}...")
        data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='C')
        # Calculate the 30-day DTE ATM IV for each date using put options
        print(f"Fetching Put Option ATM IV for {stock_ticker}...")
        data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type='P')
        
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
        # Pull the performance metrics
        if not c_trades.empty:
            return_mean, return_std, sharpe_ratio = generate_performance_metrics(c_trades)
            performance_data.append({'Ticker': stock_ticker, 'Strategy': 'Long ATM Call', 
                                     'Return Mean (%)': return_mean, 'Return STD (%)': return_std, 
                                     'Sharpe Ratio': sharpe_ratio, 'Num Trades': len(c_trades)})
        else:
            performance_data.append({'Ticker': stock_ticker, 'Strategy': 'Long ATM Call', 
                                     'Return Mean (%)': np.nan, 'Return STD (%)': np.nan, 
                                     'Sharpe Ratio': np.nan, 'Num Trades': 0})

        # Remove the spread z-score column so it is recalculated for the puts
        data = data.drop('spread_z', axis=1, inplace=False)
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
        # Pull the performance metrics
        if not p_trades.empty:
            return_mean, return_std, sharpe_ratio = generate_performance_metrics(p_trades)
            performance_data.append({'Ticker': stock_ticker, 'Strategy': 'Long ATM Put', 
                                     'Return Mean (%)': return_mean, 'Return STD (%)': return_std, 
                                     'Sharpe Ratio': sharpe_ratio, 'Num Trades': len(p_trades)})
        else:
            performance_data.append({'Ticker': stock_ticker, 'Strategy': 'Long ATM Put', 
                                     'Return Mean (%)': np.nan, 'Return STD (%)': np.nan, 
                                     'Sharpe Ratio': np.nan, 'Num Trades': 0})

        # Run the strategy for LONG STRADDLE
        if not c_trades.empty and not p_trades.empty:
            straddle_trades = pd.merge(c_trades, p_trades, on='Entry Date', how='outer', suffixes=('_C', '_P'))
            straddle_trades['Return'] = straddle_trades.apply(create_straddle_returns, axis=1)
            # Pull the performance metrics
            return_mean, return_std, sharpe_ratio = generate_performance_metrics(straddle_trades)
            performance_data.append({
                'Ticker': stock_ticker, 'Strategy': 'Long Straddle', 
                'Return Mean (%)': return_mean, 'Return STD (%)': return_std, 
                'Sharpe Ratio': sharpe_ratio, 'Num Trades': len(straddle_trades)})
        else:
            performance_data.append({
                    'Ticker': stock_ticker, 'Strategy': 'Long Straddle', 
                    'Return Mean (%)': np.nan, 'Return STD (%)': np.nan, 
                    'Sharpe Ratio': np.nan,'Num Trades': 0
                })

    performance_df = pd.DataFrame(performance_data)
    return performance_df

#===========================================================================================
# Function to run Strategy 3 (Vertical Credit Spread)
#===========================================================================================
def run_strategy_3(client, ticker, start_date, end_date, target_delta=0.25, width_multiple=2, op_type='C', lookback_window=126):
    """
    Backtests a vertical credit spread strategy (short the higher delta option and long the lower delta option).
    
    :param width_multiple: Number of strike intervals between Short and Long leg (e.g., 2 = Short Strike +/- 2 strikes).
    :param target_delta: Delta of the Short leg.
    """
    
    # Pull the relevant stock data
    data = get_stock_data(client, ticker, start_date, end_date)
    if data.empty or len(data) < lookback_window: 
        return pd.DataFrame()
    data.index = pd.to_datetime(data.index)

    # Setup price column (unadjusted for strikes, adjusted for signals)
    price_col = 'unadjusted_close' if 'unadjusted_close' in data.columns else 'close'
    
    # Filter for dates when trades are placed (Wednesdays)
    decision_dates = data[data.index.dayofweek == 2].index
    if decision_dates.empty: 
        return pd.DataFrame()
    
    # Determine the strike interval
    strike_interval = get_strike_interval(client, ticker, data[price_col].iloc[-1])
    if pd.isna(strike_interval): 
        strike_interval = 1
        
    # Loop over each decision date and place trades
    trades = []
    data.index = data.index.date
    decision_dates = decision_dates.date
    print(f"Backtesting {op_type} Vertical Spreads on {ticker} (Target Delta: {target_delta})...")
    for entry_date in tqdm(decision_dates):
        try:
            # Pull the stock price and IV
            row = data.loc[entry_date]
            spot_price = row[price_col]

            # Determine the expiration date
            exp_date = entry_date + timedelta(days=30)
            while exp_date.weekday() != 4: # Find Friday
                exp_date += timedelta(days=1)
            exp_str = exp_date.strftime('%Y-%m-%d')
            
            # Dynamic Interval Detection using re-calculated strike interval (interval could change over time)
            #strike_interval = get_strike_interval(client, ticker, spot_price)
            #if pd.isna(current_interval): 
                #strike_interval = 1
                
            # Calculate the ATM IV for the given date
            iv_entry = interpolate_ATM_IV(
                client, ticker, entry_date, spot_price, 0.0414, 
                target_maturity_days=30, strike_interval=strike_interval, option_type=op_type
            )
            # Fallback for IV if strike not found
            if pd.isna(iv_entry):
                # Try neighbor strike
                primary_strike = round(spot_price / strike_interval) * strike_interval
                if primary_strike > spot_price:
                    second_strike = primary_strike - strike_interval
                else:
                    second_strike = primary_strike + strike_interval
                iv_entry = interpolate_ATM_IV(
                    client, ticker, entry_date, second_strike, 0.0414, 
                    target_maturity_days=30, strike_interval=strike_interval, option_type=op_type
                )
            
            if pd.isna(iv_entry):
                continue
            
            # Calculate the spread width
            spread_width = strike_interval * width_multiple

            # Find the SHORT Strike
            short_strike = get_strike_by_delta(client, ticker, entry_date, spot_price, iv_entry, target_delta, exp_str, op_type)
            if not short_strike: 
                continue
            
            # Find the LONG Strike
            if op_type == 'C':
                long_strike = short_strike + spread_width
            else:
                long_strike = short_strike - spread_width
                
            # Pull the options prices for the long and short legs
            short_ticker = build_option_ticker(ticker, exp_str, op_type, short_strike)
            aggs = client.get_aggs(short_ticker, 1, 'day', entry_date, entry_date)
            short_price = aggs[0].close                
            long_ticker = build_option_ticker(ticker, exp_str, op_type, long_strike)
            aggs = client.get_aggs(long_ticker, 1, 'day', entry_date, entry_date)
            long_price = aggs[0].close 

            
            # Credit Received
            net_credit = short_price - long_price
            
            # If credit is negative (e.g. bad data/wide spreads), skip trade
            if net_credit <= 0: 
                continue

            # If expiry is not included in the data, skip this trade
            if exp_date not in data.index:
                continue
                            
            # Calculate the payoff
            final_spot = data.loc[exp_date][price_col]
            if op_type == 'C':
                short_payout = max(0, final_spot - short_strike)
                long_payout = max(0, final_spot - long_strike)
            else:
                short_payout = max(0, short_strike - final_spot)
                long_payout = max(0, long_strike - final_spot)
            # Net loss on the spread positions at expiration (paid to settle the spread)
            settlement_cost = short_payout - long_payout
            
            # Total PnL (Initial Credit - Settlement)
            option_payoff = net_credit - settlement_cost
            
            # Max Loss (Width of Strikes - Credit Received)
            max_risk = spread_width - net_credit
            option_return = option_payoff / max_risk if max_risk > 0 else 0
            
            trades.append({
                'Entry Date': entry_date,
                'Expiration': exp_date,
                'Option Type': "Call" if op_type == 'C' else "Put",
                'Spot': spot_price,
                'Short Strike': short_strike,
                'Long Strike': long_strike,
                'Width': spread_width,
                'Credit': net_credit,
                'Max Risk': max_risk,
                'Exit Spot': final_spot,
                'Dollar Payoff': option_payoff,
                'Return': option_return
            })
            
        except:
            continue
            
    return pd.DataFrame(trades)

#===========================================================================================
# Function to run Strategy 4 (Long Volatility and Long Valuation)
#===========================================================================================
def run_strategy_4(client, data, stock_ticker, iv_lookback_window=126, pe_lookback_window=252, iv_z_threshold=-1, pe_z_threshold=-1, dte_target=30, strike_interval=1, rf=0.0414, op_type='C'):
    """
    Strategy 4: Long Double Discount (Low IV and Low Valuation)
    Enter long position when:
    1. Implied Volatility is historically low (IV Z-Score < threshold)
    2. P/E Ratio is historically low (P/E Z-Score < threshold)
    """
    
    # Calculate P/E ratio if not already calculated
    if 'pe_ratio' not in data.columns:
        data = calculate_historical_pe(client, stock_ticker, data)
        
    # Calculate rolling stats for IV
    if op_type + '_IV_z' not in data.columns:
        rolling_iv = data[op_type + '_ATM_IV'].rolling(window=iv_lookback_window, min_periods=round(0.75 * iv_lookback_window))
        data[op_type + '_IV_mean'] = rolling_iv.mean()
        data[op_type + '_IV_std'] = rolling_iv.std()
        data[op_type + '_IV_z'] = (data[op_type + '_ATM_IV'] - data[op_type + '_IV_mean']) / data[op_type + '_IV_std']

    # Calculate rolling stats for P/E ratio
    if 'pe_z' not in data.columns:
        rolling_pe = data['pe_ratio'].rolling(window=pe_lookback_window, min_periods=round(0.75 * pe_lookback_window))
        data['pe_mean'] = rolling_pe.mean()
        data['pe_std'] = rolling_pe.std()
        data['pe_z'] = (data['pe_ratio'] - data['pe_mean']) / data['pe_std']

    # Remove rows with missing values
    data = data.dropna()
    if data.empty:
        print(f"Skipping {stock_ticker}: Not enough data to calculate z-scores.")
        return pd.DataFrame()
    
    # Use unadjusted close if available, else standard close
    price_col = 'unadjusted_close' if 'unadjusted_close' in data.columns else 'close'
    
    # Define Decision Dates (Wednesdays)
    try:
        data.index = pd.to_datetime(data.index)
        start_date = data[data.index.dayofweek == 2].index[0]
        end_date = data[data.index.dayofweek == 2].index[-1]
        decision_dates = pd.date_range(start=start_date, end=end_date, freq='W-WED')
        final_date = data.index[-1]
    except:
        return pd.DataFrame()

    trades = []
    
    # Trade Execution
    for entry_date in tqdm(decision_dates, desc=f"Backtesting Strategy 4 on {stock_ticker}"):
        # Handle non-trading days and select closest trading day
        if entry_date not in data.index:
            entry_date = data.index.asof(entry_date)
        
        # Pull the data for the given entry date
        row = data.loc[entry_date]
            
        # Check if both IV and P/E ratio meet their respective z-score thresholds
        iv_signal = row[op_type + '_IV_z'] < iv_z_threshold
        pe_signal = row['pe_z'] < pe_z_threshold
        
        if iv_signal and pe_signal:
            
            # Define Expiration
            exp_date = entry_date + timedelta(days=dte_target)
            if exp_date > final_date: continue
            if exp_date not in data.index:
                exp_date = data.index.asof(exp_date)
            
            # Calculate entry details
            spot_price = row[price_col]
            iv_entry = row[op_type + '_ATM_IV']
            strike = round(spot_price / strike_interval) * strike_interval
            # Specify a second strike if the first strike cannot be found
            if strike > spot_price:
                secondary_strike = strike - strike_interval
            else:
                secondary_strike = strike + strike_interval   
            candidates = [strike, secondary_strike]
            
            option_price = None
            
            # Pull the actual market price (entry price)
            for k in candidates:
                # Pull the actual market price (entry price)
                option_ticker = build_option_ticker(stock_ticker, exp_date.strftime('%Y-%m-%d'), op_type, k)
                
                # Query Massive for the specific date's data
                trade_aggs = client.get_aggs(
                    ticker=option_ticker,
                    multiplier=1,
                    timespan='day',
                    from_=entry_date.strftime('%Y-%m-%d'),
                    to=entry_date.strftime('%Y-%m-%d')
                )
                
                if trade_aggs:
                    option_price = trade_aggs[0].close
                    strike = k
                    break
                
            if option_price is None:
                # Estimate the option price using the Black-Scholes model
                print(f"Warning: No trades for {option_ticker} on {entry_date.date()}. Using Black-Scholes.")
                t_years = (exp_date - entry_date).days / 365.25
                try:
                    option_price = black_scholes(op_type.lower(), spot_price, strike, t_years, rf, iv_entry) 
                except:
                    print("API Error fetching price")
                    continue
            
            # Pull the spot price of the stock at expiration
            final_spot = data.loc[exp_date]['close']
            
            # Calculate the return
            if op_type == 'C':
                intrinsic_value = max(0, final_spot - strike)
            else:
                intrinsic_value = max(0, strike - final_spot)
            option_payoff = intrinsic_value - option_price
            option_return = option_payoff / option_price
            
            # Log the trade
            trades.append({
                'Entry Date': entry_date,
                'Expiration Date': exp_date,
                'Stock Price': spot_price,
                'P/E Ratio': row['pe_ratio'],
                'P/E Z-Score': row['pe_z'],
                'Strike': strike,
                'IV Entry': iv_entry,
                'IV Z-Score': row[op_type + '_IV_z'],
                'Cost': option_price,
                'Exit Value': intrinsic_value,
                'Dollar Payoff': option_payoff,
                'Return': option_return
            })
    
    return pd.DataFrame(trades)

#===========================================================================================
# Function to run Strategy 5 (Long Low IV and Time-Series Momentum)
#===========================================================================================
def run_strategy_5(client, data, stock_ticker, iv_lookback_window=126, mom_lookback_window=126, iv_z_threshold=-1, mom_t_threshold=1, dte_target=30, strike_interval=1, rf=0.0414, op_type='C'):
    """
    Strategy 5: Low IV and Trend Following
    Enter long position when:
    1. IV is historically low (IV Z-Score < threshold)
    2. Time-Series Momentum is strong (Mean Return > 0 or a reference return)
    """
    
    # Calculate daily log returns
    data['log_return'] = np.log(data['close'] / data['close'].shift(1))
    
    # Calculate rolling mean and standard deviation of returns
    rolling = data['log_return'].rolling(window=mom_lookback_window, min_periods=round(0.75 * mom_lookback_window))
    data['mom_mean'] = rolling.mean()
    data['mom_std'] = rolling.std()
    
    # Calculate the t-stat for mean returns over the lookback period
    rolling_count = data['log_return'].rolling(window=mom_lookback_window).count()
    data['mom_t_stat'] = (data['mom_mean'] / data['mom_std']) * np.sqrt(rolling_count)

    # Calculate rolling stats for IV
    if op_type + '_IV_z' not in data.columns:
        rolling_iv = data[op_type + '_ATM_IV'].rolling(window=iv_lookback_window, min_periods=round(0.75 * iv_lookback_window))
        data[op_type + '_IV_mean'] = rolling_iv.mean()
        data[op_type + '_IV_std'] = rolling_iv.std()
        data[op_type + '_IV_z'] = (data[op_type + '_ATM_IV'] - data[op_type + '_IV_mean']) / data[op_type + '_IV_std']

    # Remove rows with missing values
    data = data.dropna()
    if data.empty:
        print(f"Skipping {stock_ticker}: Not enough data to calculate z-scores.")
        return pd.DataFrame()
    
    # Use unadjusted close for strike selection
    price_col = 'unadjusted_close' if 'unadjusted_close' in data.columns else 'close'
    
    # Define Decision Dates (Wednesdays)
    try:
        data.index = pd.to_datetime(data.index)
        start_date = data[data.index.dayofweek == 2].index[0]
        end_date = data[data.index.dayofweek == 2].index[-1]
        decision_dates = pd.date_range(start=start_date, end=end_date, freq='W-WED')
        final_date = data.index[-1]
    except:
        return pd.DataFrame()

    trades = []
    
    # Trade Execution
    for entry_date in tqdm(decision_dates, desc=f"Backtesting Strategy 5 on {stock_ticker}"):
        # Handle non-trading days and select closest trading day
        if entry_date not in data.index:
            entry_date = data.index.asof(entry_date)
        
        # Pull the data for the given entry date
        row = data.loc[entry_date]
            
        # Check if both IV and Momentum meet their respective thresholds
        iv_signal = row[op_type + '_IV_z'] < iv_z_threshold
        if (op_type == 'C'):
            mom_signal = row['mom_t_stat'] > mom_t_threshold
        else:
            mom_signal = row['mom_t_stat'] < mom_t_threshold

        if iv_signal and mom_signal:
            
            # Define Expiration
            exp_date = entry_date + timedelta(days=dte_target)
            if exp_date > final_date: continue
            if exp_date not in data.index:
                exp_date = data.index.asof(exp_date)
            
            # Calculate entry details
            spot_price = row[price_col]
            iv_entry = row[op_type + '_ATM_IV']
            strike = round(spot_price / strike_interval) * strike_interval
            # Specify a second strike if the first strike cannot be found
            if strike > spot_price:
                secondary_strike = strike - strike_interval
            else:
                secondary_strike = strike + strike_interval   
            candidates = [strike, secondary_strike]
            
            option_price = None
            
            # Pull the actual market price (entry price)
            for k in candidates:
                # Pull the actual market price (entry price)
                option_ticker = build_option_ticker(stock_ticker, exp_date.strftime('%Y-%m-%d'), op_type, k)
                
                # Query Massive for the specific date's data
                trade_aggs = client.get_aggs(
                    ticker=option_ticker,
                    multiplier=1,
                    timespan='day',
                    from_=entry_date.strftime('%Y-%m-%d'),
                    to=entry_date.strftime('%Y-%m-%d')
                )
                
                if trade_aggs:
                    option_price = trade_aggs[0].close
                    strike = k
                    break
                
            if option_price is None:
                # Estimate the option price using the Black-Scholes model
                print(f"Warning: No trades for {option_ticker} on {entry_date.date()}. Using Black-Scholes.")
                t_years = (exp_date - entry_date).days / 365.25
                try:
                    option_price = black_scholes(op_type.lower(), spot_price, strike, t_years, rf, iv_entry) 
                except:
                    print("API Error fetching price")
                    continue
                
            # Pull the spot price of the stock at expiration
            final_spot = data.loc[exp_date]['close']
            
            # Calculate the return
            if op_type == 'C':
                intrinsic_value = max(0, final_spot - strike)
            else:
                intrinsic_value = max(0, strike - final_spot)
            option_payoff = intrinsic_value - option_price
            option_return = option_payoff / option_price
            
            # Calculate the annualized geometric mean return over the lookback period
            cagr = np.exp(row['mom_mean'] * 252) - 1
            
            # Log the trade
            trades.append({
                'Entry Date': entry_date,
                'Expiration Date': exp_date,
                'Stock Price': spot_price,
                'IV Entry': iv_entry,
                'IV Z-Score': row[op_type + '_IV_z'],
                'CAGR': cagr,
                'Momentum T-Stat': row['mom_t_stat'],
                'Strike': strike,
                'Cost': option_price,
                'Dollar Payoff': option_payoff,
                'Return': option_return
            })
    
    return pd.DataFrame(trades)

#===========================================================================================
# Function to run Strategy 6 (Long Low IV and Cross-Sectional Momentum)
#===========================================================================================
def run_strategy_6(client, ticker_list, start_date, end_date, iv_lookback_window=126, mom_lookback_window=126, top_n=5, iv_z_threshold=-1, dte_target=30, rf=0.0414, op_type='C'):
    """
    Strategy 6: Long Low IV and Relative Strength Leaders
    Enter long position when:
    1. IV is historically low (IV Z-Score < threshold)
    2. Underlying is in top N based on cross-sectional momentum rank
    """
    
    # Batch Data Fetching
    print("Pre-fetching data for Cross-Sectional Ranking (Strategy 6)...")
    
    ticker_data = {}
    ranking_matrix = pd.DataFrame() # Index=Date, Cols=Tickers, Val=6m Return
    iv_z_matrix = pd.DataFrame()    # Index=Date, Cols=Tickers, Val=IV Z-Score
    
    for stock_ticker in tqdm(ticker_list):
        try:
            # Pull the stock data
            data = get_stock_data(client, stock_ticker, start_date, end_date)
            time.sleep(12.1)
            if data.empty or len(data) < iv_lookback_window or len(data) < mom_lookback_window: 
                continue
            
            # Calculate momentum based on the return in the lookback window
            # Standard Cross-Sectional Mom uses raw return, not risk-adjusted
            data['mom_return'] = data['close'].pct_change(periods=mom_lookback_window)
            
            # Pull the strike interval using near the money strikes
            spot_price = yf.Ticker(stock_ticker).fast_info.last_price
            strike_interval = get_strike_interval(client, stock_ticker, spot_price) 
            
            # Calculate the 30-day DTE ATM IV for each date
            data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=dte_target, strike_interval=strike_interval, option_type=op_type)
            
            # Calculate rolling stats for IV
            rolling_iv = data['ATM_IV'].rolling(window=iv_lookback_window, min_periods=round(0.75 * iv_lookback_window))
            data['IV_mean'] = rolling_iv.mean()
            data['IV_std'] = rolling_iv.std()
            data['IV_z'] = (data['ATM_IV'] - data['IV_mean']) / data['IV_std']
            
            # Store Metrics
            ranking_matrix[stock_ticker] = data['mom_return']
            iv_z_matrix[stock_ticker] = data['IV_z']
            
            # Store Data for Trade Execution
            ticker_data[stock_ticker] = data 
            
        except Exception as e:
            continue
            
    # TRADE EXECUTION
    rebalance_dates = pd.date_range(start=ranking_matrix.index[0], end=ranking_matrix.index[-1], freq='W-WED')
    trades = []
    print("Running Portfolio Rebalance...")
    
    for date in tqdm(rebalance_dates):
        if date not in ranking_matrix.index:
            date = ranking_matrix.index.asof(date)
        if pd.isna(date): continue
        
        # Get top N performers and sort in descending order
        day_returns = ranking_matrix.loc[date].dropna()
        if day_returns.empty: 
            continue
        top_performers = day_returns.sort_values(ascending=False).head(top_n).index.tolist()
        
        # B. FILTER & EXECUTE
        for ticker in top_performers:
            # Check if IV Z-Score is valid for this ticker on this day
            if ticker not in iv_z_matrix.columns: continue
            
            current_iv_z = iv_z_matrix.loc[date, ticker]
            
            # SIGNAL: Only buy the winner if options are cheap
            if current_iv_z < iv_z_threshold:
                
                # --- EXECUTE TRADE (Buy Call) ---
                df = ticker_data_store[ticker]
                row = df.loc[date]
                spot = row['close'] 
                iv = row['C_ATM_IV']
                
                # Expiration
                exp_date = date + timedelta(days=dte_target)
                if exp_date > df.index[-1]: continue
                if exp_date not in df.index: exp_date = df.index.asof(exp_date)
                
                # Strike (Approximate for Portfolio sim)
                strike = round(spot / 1) * 1 
                
                # Price (Use Black Scholes for portfolio speed/robustness)
                t_years = (exp_date - date).days / 365.25
                try:
                    cost = black_scholes('c', spot, strike, t_years, rf, iv)
                    final_spot = df.loc[exp_date]['close']
                    payoff = max(0, final_spot - strike) - cost
                    
                    portfolio_trades.append({
                        'Date': date,
                        'Ticker': ticker,
                        'Strategy': 'Top_Mom_Low_IV',
                        'Rank Return': day_returns[ticker],
                        'IV Z': current_iv_z,
                        'Return': payoff / cost if cost > 0 else 0
                    })
                except:
                    continue

    return pd.DataFrame(portfolio_trades)