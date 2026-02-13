#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Options Strategy Backtesting Helper Functions
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta, datetime
import yfinance as yf
from py_vollib.black_scholes.greeks.analytical import delta
from tqdm import tqdm
from collections import Counter
import time
import warnings

from stock_helpers import get_stock_data

#===========================================================================================
# Function to build the option ticker
#===========================================================================================
def build_option_ticker(stock_ticker, expiration_date, op_type, strike_price):
    """
    Builds a Massive compliant option ticker string.
    
    :param stock_ticker: e.g., "TSLA"
    :param expiration_date: e.g., "2026-01-16"
    :param op_type: 'C' or 'P'
    :param strike_price: e.g., 250 or 252.5
    """
    # Format date: 2026-01-16 -> 260116
    exp_str = expiration_date.replace('-', '')[2:]
    # Format strike: 250 -> 00250000
    strike_str = f"{int(strike_price * 1000):08d}"
    
    return f"O:{stock_ticker}{exp_str}{op_type.upper()}{strike_str}"


#===========================================================================================
# Function to get the strike interval for a given underlying
#===========================================================================================
def get_strike_interval(client, ticker, spot_price):
    """
    Automatically detects the ATM strike interval (e.g. $1, $2.5, $5) 
    by analyzing the actual option chain.
    """
    try:
        # Find the next standard expiration date
        target_exp = date.today()
        while target_exp.weekday() != 4 or (target_exp - date.today()).days < 2:
            target_exp += timedelta(days=1)
            
        # Query the option chain
        option_chain = client.list_options_contracts(
            underlying_ticker=ticker, 
            expiration_date=target_exp.strftime('%Y-%m-%d'),
            contract_type='call',
            limit=100
        )
        contracts = [c for c in option_chain]
            
        if not contracts:
            print(f"No contracts found for {ticker} on {target_exp}.")
            return np.nan
            
        # Extract strikes and filter for near money strikes
        strikes = sorted([c.strike_price for c in contracts])
        near_money_strikes = [k for k in strikes if 0.8 * spot_price < k < 1.2 * spot_price]
        
        # Fallback if near money strikes are not found
        if len(near_money_strikes) < 2:
            near_money_strikes = strikes 
            
        # Calculate strike differences
        diffs = np.diff(near_money_strikes)
        diffs = [round(x, 3) for x in diffs]
        
        if not diffs:
            return np.nan
            
        # Find the most common interval
        strike_interval = Counter(diffs).most_common(1)[0][0]
        
        return float(strike_interval)

    except Exception as e:
        print(f"Error detecting strike interval for {ticker}: {e}")
        return np.nan

#===========================================================================================
# Function to generate performance metrics
#===========================================================================================
def create_straddle_returns(row):
    call_r = row['Return_C']
    put_r = row['Return_P']  
    if pd.notna(call_r) and pd.notna(put_r):
        return 0.5 * call_r + 0.5 * put_r
    elif pd.notna(call_r): 
        return call_r 
    elif pd.notna(put_r): 
        return put_r 
    else: 
        return np.nan
    
#===========================================================================================
# Function to get the strike closest to the specified delta
#===========================================================================================
def get_strike_by_delta(client, ticker, date_val, spot_price, iv, target_delta, expiration, op_type='C'):
    """
    Finds the strike price closest to the target delta.
    Uses ATM IV as a proxy for the entire chain (Flat Skew assumption).
    """
    try:
        # Pull the option chain for the given expiration
        if op_type == 'C':
            min_k, max_k = spot_price, spot_price * 1.3
        else:
            min_k, max_k = spot_price * 0.7, spot_price   
        chain = client.list_options_contracts(
            underlying_ticker=ticker,
            expiration_date=expiration,
            contract_type='call' if op_type == 'C' else 'put',
            strike_price_gte=min_k,
            strike_price_lte=max_k,
            expired=True,
            limit=100
        )
        
        # Filter manually for range (API filtering can introduce problems)
        strikes = [c.strike_price for c in chain]
        if not strikes: 
            return None
        
        # Iterate and calculate delta
        best_strike = None
        min_diff = 10
        t_years = (pd.to_datetime(expiration) - pd.to_datetime(date_val)).days / 365.25
        for k in strikes:
            try:
                # Calculate Delta
                d = delta(op_type.lower(), spot_price, k, t_years, 0.0414, iv)
                
                # Determine if the calculated delta is closest to the target delta
                diff = abs(abs(d) - abs(target_delta))
                if diff < min_diff:
                    min_diff = diff
                    best_strike = k
            except:
                continue
                
        return best_strike

    except:
        print(f"Error finding delta-matched strike for {ticker}")
        return None

#===========================================================================================
# Function to get the historical P/E ratio for a given stock
#===========================================================================================
def calculate_historical_pe(client, ticker, stock_data):
    """
    Constructs a daily historical P/E ratio series using Massive Financials.
    The stock price and the basic EPS from Massive are used to calculate the P/E ratio.
    """
    
    # Pull quarterly financials and extract basic EPS from income statement
    financials = []
    for f in client.vx.list_stock_financials(ticker, timeframe='quarterly', limit=20):
        # Pull the filing date
        report_date = f.filing_date
            
        # Fallback: "Safe Lag" Heuristic
        if not report_date and f.end_date:
            # Assume the report came out 45 days after the quarter ended (conservative enough to avoid look-ahead bias for most large caps)
            period_end = pd.to_datetime(f.end_date)
            report_date = (period_end + timedelta(days=45)).strftime('%Y-%m-%d')
            
        # Pull the basic EPS
        if f.financials.income_statement.basic_earnings_per_share:
            if f.financials.income_statement.basic_earnings_per_share.value is not None:
                financials.append({
                    'date': report_date, # Use the filing date (when the market knew)
                    'eps': f.financials.income_statement.basic_earnings_per_share.value
                })
    
    if not financials:
        stock_data['pe_ratio'] = np.nan
        return stock_data
    
    # Convert the EPS data to a DataFrame
    eps_df = pd.DataFrame(financials)
    eps_df['date'] = pd.to_datetime(eps_df['date'])
    eps_df = eps_df.sort_values('date')
    
    # Adjust historical EPS to match the "Adjusted Price" when stock splits occur    
    splits = client.list_splits(ticker, limit=20)
    for split in splits:
        split_date = pd.to_datetime(split.execution_date)
        # Factor to calculate adjusted EPS (e.g. 10-for-1 split, Factor = 0.1)
        factor = split.split_from / split.split_to
        # Apply this factor to all earnings filings before the split date
        eps_df.loc[eps_df['date'] < split_date, 'eps'] *= factor
        
    # Calculate rolling 4 sum on the raw quarterly data to get TTM series and reindex to daily
    eps_df['ttm_eps'] = eps_df['eps'].rolling(window=4).sum()
    
    # Ensure indexes are sorted and valid
    stock_data.index = pd.to_datetime(stock_data.index)
    stock_data = stock_data.sort_index()
    
    # Merge EPS data with the stock data and use the most recent past TTM EPS for each date
    stock_data = pd.merge_asof(
        stock_data.reset_index(),
        eps_df[['date', 'ttm_eps']],
        left_on='date',
        right_on='date',
        direction='backward'
    ).set_index('date')
    
    # Calculate the P/E ratio and E/P ratio (removes singularity at 0 earnings)
    stock_data['pe_ratio'] = stock_data['close'] / stock_data['ttm_eps']
    stock_data['earnings_yield'] = stock_data['ttm_eps'] / stock_data['close']
    
    return stock_data

#===========================================================================================
# Function to generate current P/E ratio z-scores for a list of tickers
#===========================================================================================
def get_current_pe_z_scores(client, ticker_list, lookback_window=104):
    """
    Scans a list of tickers and returns their current P/E ratio z-score based on the past N weeks.
    """
    results = []
    
    # Define the date range for the data
    start_date = (datetime.today() - timedelta(weeks=104)).strftime('%Y-%m-%d')
    end_date = datetime.today().strftime('%Y-%m-%d')
    
    print(f"Scanning {len(ticker_list)} tickers for P/E ratio...")
    
    for stock_ticker in tqdm(ticker_list):
        print(f"Calculating P/E Ratio z-score on {stock_ticker}")
        try:
            # Pull the relevant stock data
            data = get_stock_data(client, stock_ticker, start_date, end_date)
            time.sleep(12.1)
            if data.empty or len(data) < lookback_window:
                continue
                
            # Calculate the P/E ratio
            data = calculate_historical_pe(client, stock_ticker, data)
            time.sleep(12.1)
            
            # Continue if more than 25% of the P/E ratio data is missing
            if np.sum(data['pe_ratio'].isnull()) > np.round(0.25*len(data)):
                continue
            
            # Identify if not all EPS values are positive (could inflate volatility for close to 0 EPS values)
            all_positive = data['ttm_eps'].min() > 0
            
            # Calculate the P/E ratio z-score based on the lookback window    
            pe_current = data.iloc[-1]['pe_ratio']
            pe_mean = data['pe_ratio'].mean()
            pe_std = data['pe_ratio'].std()
            pe_z_score = (pe_current - pe_mean) / pe_std
            
            # Calculate the E/P ratio (earnings yield) z-score based on the lookback window    
            ep_current = data.iloc[-1]['earnings_yield']
            ep_mean = data['earnings_yield'].mean()
            ep_std = data['earnings_yield'].std()
            ep_z_score = (ep_current - ep_mean) / ep_std
                
            results.append({
                'Ticker': stock_ticker,
                'Price': np.round(data.close.iloc[-1], 2),
                'P/E Ratio': np.round(pe_current, 2),
                'Mean P/E': np.round(pe_mean, 2),
                'P/E z-score': np.round(pe_z_score, 2),
                'Positive EPS History': all_positive,
                'Earnings Yield': np.round(ep_current, 2),
                'Mean Earnings Yield': np.round(ep_mean, 2),
                'Earnings Yield z-score': np.round(ep_z_score, 2),
                'Reference Date': data.index[-1]
            })
            
        except Exception as e:
            print(f"Error on {stock_ticker}: {e}")
            
    results = pd.DataFrame(results)
    if not results.empty:
        results = results.sort_values(by='P/E z-score', ascending=True)
        
    return results
