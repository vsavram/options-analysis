#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions to help calculate and plot implied volatility and realized volatility
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import timedelta, datetime
import yfinance as yf
from py_vollib.black_scholes_merton import implied_volatility
import warnings
from tqdm import tqdm
import time

from stock_helpers import get_stock_data
from options_backtesting_helpers import build_option_ticker, get_strike_interval

#===========================================================================================
# Function to calculate the realized volatility of a given stock
#===========================================================================================    
def calculate_realized_vol(stock_data, window=30):
    """
    Calculates Annualized Realized Volatility using Log Returns.
    
    Parameters:
    - stock_data: DataFrame with a 'close' column
    - window: Rolling window size (days)
    """
    # Calculate the log returns
    stock_data['log_return'] = np.log(stock_data['close'] / stock_data['close'].shift(1))
    
    # Calculate the rolling standard deviation (realized volatility) and annualize
    stock_data['realized_volatility'] = stock_data['log_return'].rolling(window=window).std() * np.sqrt(252)
    
    return stock_data

#===========================================================================================
# Function to calculate the ATM IV using the Black-Scholes model
#===========================================================================================
def pull_ATM_IV(client, stock_ticker, as_of_date, expiration_date, stock_price, rf, strike_interval=1, option_type='C'):
    """
    Calculates the ATM IV using the Black-Scholes model.
    Massive does not provide Greeks or IV from historical data.
    """
    
    # Round the stock price to the nearest strike interval to find the ATM strike
    atm_strike = round(stock_price / strike_interval) * strike_interval
    
    # Build the ticker
    option_ticker = build_option_ticker(stock_ticker, expiration_date, option_type, atm_strike)
    
    # Pull the daily open/close data (aggregates)
    aggs = client.get_aggs(
        ticker=option_ticker,
        multiplier=1,
        timespan='day',
        from_=as_of_date,
        to=as_of_date
    )
        
    # Check if data exists
    if aggs:
        # Use the close price of the option
        option_price = aggs[0].close
    else:
        return np.nan
        
    # Time to maturity in years
    as_of_date = datetime.strptime(as_of_date, "%Y-%m-%d").date()
    expiration_date = datetime.strptime(expiration_date, "%Y-%m-%d").date()
    t_years = (expiration_date - as_of_date).days / 365.25
        
    # Use the py_vollib solver to calculate IV from the Black-Scholes model
    iv = implied_volatility.implied_volatility(
        price=option_price,
        S=stock_price,
        K=atm_strike,
        t=t_years,
        r=rf,
        q=0.0,
        flag=option_type.lower()
    )
        
    return iv

#===========================================================================================
# Function to interpolate the IV for a given date (to better estimate monthly IV)
#===========================================================================================
def interpolate_ATM_IV(client, stock_ticker, calculation_date, stock_price, rf, target_maturity_days=30, strike_interval=1, option_type='C'):
    """
    Calculates the synthetic, constant-maturity IV for a single day
    by interpolating variance between the two bracketing expirations.
    """
    # Find term structures that most closely braket 30 days        
    target_date = calculation_date + timedelta(days=target_maturity_days)
    if target_date.weekday() in [0, 1, 2, 3]:
        days_since_exp = target_date.weekday() + 3
    else:
        days_since_exp = target_date.weekday() - 4
    t1_exp = target_date - timedelta(days=days_since_exp)
    t2_exp = t1_exp + timedelta(weeks=1)
        
    # Calculate DTE for T1 and T2
    DTE_1 = (t1_exp - calculation_date).days
    DTE_2 = (t2_exp - calculation_date).days
    
    # Convert date objects to ISO strings for the API call
    t1_exp = t1_exp.isoformat()
    t2_exp = t2_exp.isoformat()
    calculation_date = calculation_date.isoformat()
    
    # Pull the ATM IVs for these dates
    iv_1 = pull_ATM_IV(client, stock_ticker, calculation_date, t1_exp, stock_price, rf, strike_interval=strike_interval, option_type=option_type)
    iv_2 = pull_ATM_IV(client, stock_ticker, calculation_date, t2_exp, stock_price, rf, strike_interval=strike_interval, option_type=option_type)
    
    # Failed to get IV for one of the legs
    if pd.isna(iv_1):
        print(f'Failed to get IV for {stock_ticker} contract with expiration {t1_exp}')
        return np.nan
    elif pd.isna(iv_2):
        print(f'Failed to get IV for {stock_ticker} contract with expiration {t2_exp}')
        return np.nan

    # Perform the linear interpolation on Variance
    var_1, var_2 = iv_1 ** 2, iv_2 ** 2
    w_1 = (DTE_2 - target_maturity_days) / (DTE_2 - DTE_1)
    w_2 = (target_maturity_days - DTE_1) / (DTE_2 - DTE_1)
    interpolated_var = (w_1 * var_1) + (w_2 * var_2)
    
    # Convert back to Volatility (IV)
    interpolated_iv = np.sqrt(interpolated_var)
    
    return interpolated_iv    

#===========================================================================================
# Function to pull the ATM implied volatility for a given DTE
#===========================================================================================
def create_ATM_IV_column(client, ticker, stock_data, rf=0.0414, dte=30, strike_interval=1, option_type='C'):
    """
    Pulls the ATM Implied Volatility for a given DTE (uses interpolation to match DTE).
    """
    print(f"Pulling IV for {ticker}...")
    
    # Use unadjusted close if available, else standard close
    price_col = 'unadjusted_close' if 'unadjusted_close' in stock_data.columns else 'close'
    
    # Fetch/Interpolate Implied Volatility (ATM, 30-day)
    iv_list = []
    dates = stock_data.index
    
    # Fetch/Interpolate ATM IV for each day
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for date in tqdm(dates, desc="Fetching Historical IV"):
            #try:
                stock_price = stock_data.loc[date, price_col]
                
                # Use stock price to find the ATM strike, then get that option's IV
                iv = interpolate_ATM_IV(
                    client, 
                    stock_ticker=ticker,
                    calculation_date=date, 
                    stock_price=stock_price, 
                    rf=rf,
                    target_maturity_days=dte,
                    strike_interval=strike_interval,
                    option_type=option_type
                )
                
                # If IV cannot be calculated, try the second closest strike price 
                if pd.isna(iv):
                    primary_strike = round(stock_price / strike_interval) * strike_interval
                    if primary_strike > stock_price:
                        stock_price = primary_strike - strike_interval
                    else:
                        stock_price = primary_strike + strike_interval  
                    iv = interpolate_ATM_IV(
                        client, 
                        stock_ticker=ticker,
                        calculation_date=date, 
                        stock_price=stock_price, 
                        rf=rf,
                        target_maturity_days=dte,
                        strike_interval=strike_interval,
                        option_type=option_type
                    )
                    
                iv_list.append(iv)
            #except:
                #iv_list.append(np.nan)
    
    # Add the column with the IV for each date
    stock_data[option_type + '_ATM_IV'] = iv_list

    return stock_data

#===========================================================================================
# Function to create a 1x2 grid of plots with ATM IV over time for calls and puts
#===========================================================================================
def plot_ATM_IV(data, ticker, dte):
    """
    Generates the 2x1 grid plot for ATM IV over time.
    
    :param df: DataFrame containing columns 'C_ATM_IV', 'P_ATM_IV' and a date index
    """
    
    # Calculate the mean and standard devation of ATM IV for calls
    data_call = data[['close', 'C_ATM_IV']].copy()
    data_call['C_ATM_IV'] = data_call['C_ATM_IV'] * 100
    mean_call = data_call['C_ATM_IV'].mean()
    std_call = data_call['C_ATM_IV'].std()
    # Calculate the mean and standard devation of ATM IV for puts
    data_put = data[['close', 'P_ATM_IV']].copy()
    data_put['P_ATM_IV'] = data_put['P_ATM_IV'] * 100
    mean_put = data_put['P_ATM_IV'].mean()
    std_put = data_put['P_ATM_IV'].std()

    # Create the 2x1 subplot grid
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    plt.subplots_adjust(hspace=0.3, wspace=0.2)
    fig.suptitle(f'{ticker} ATM Implied Volatility (DTE = {dte})', fontsize=18)

    # ATM IV for calls
    axes[0].plot(data_call.index, data_call['C_ATM_IV'], '-', color='#122599')
    axes[0].axhline(mean_call, color='black', linestyle='--', label=f'Mean ({mean_call:.1f}%)')
    axes[0].axhline(mean_call + std_call, color='red', linestyle='--', label=f'+1 Std Dev ({(mean_call + std_call):.1f}%)')
    axes[0].axhline(mean_call - std_call, color='red', linestyle='--', label=f'-1 Std Dev ({(mean_call - std_call):.1f}%)')
    axes[0].set_title('Call ATM IV', fontsize=16)
    axes[0].set_ylabel('ATM IV (%)', fontsize=14)
    axes[0].set_xlabel('Date', fontsize=14)
    axes[0].legend(loc='upper left')
    axes[0].grid(True, alpha=0.3)
    
    # ATM IV for puts
    axes[1].plot(data_put.index, data_put['P_ATM_IV'], '-', color='#122599')
    axes[1].axhline(mean_put, color='black', linestyle='--', label=f'Mean ({mean_put:.1f}%)')
    axes[1].axhline(mean_put + std_put, color='red', linestyle='--', label=f'+1 Std Dev ({(mean_put + std_put):.1f}%)')
    axes[1].axhline(mean_put - std_put, color='red', linestyle='--', label=f'-1 Std Dev ({(mean_put - std_put):.1f}%)')
    axes[1].set_title('Put ATM IV', fontsize=16)
    axes[1].set_ylabel('ATM IV (%)', fontsize=14)
    axes[1].set_xlabel('Date', fontsize=14)
    axes[1].legend(loc='upper left')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    return fig

#===========================================================================================
# Function to plot realized volatility over time
#===========================================================================================
def plot_RV(data, ticker, dte):
    # Calculate the mean and standard devation of realized volatility
    rv_mean = (data['realized_volatility'] * 100).mean()
    rv_std = (data['realized_volatility'] * 100).std()
    
    plt.figure(figsize=(14, 7))
    plt.plot(data.index, data['realized_volatility'] * 100, '-', color='#122599')
    plt.axhline(rv_mean, color='black', linestyle='--', label=f'Mean ({rv_mean:.1f}%)')
    plt.axhline(rv_mean + rv_std, color='red', linestyle='--', label=f'+1 Std Dev ({(rv_mean + rv_std):.1f}%)')
    plt.axhline(rv_mean - rv_std, color='red', linestyle='--', label=f'-1 Std Dev ({(rv_mean - rv_std):.1f}%)')
    plt.title(f'{ticker} Realized Volatility (DTE = {dte})', fontsize=16)
    plt.ylabel('Realized Volatility (%)', fontsize=16)
    plt.xlabel('Date', fontsize=16)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.legend(loc='upper left', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt

#===========================================================================================
# Function to generate current IV z-scores for a list of tickers
#===========================================================================================
def get_current_IV_z_scores(client, ticker_list, lookback_window=126, rf=0.0414, op_type='C'):
    """
    Scans a list of tickers and returns their current IV z-score.
    """
    results = []
    
    # Define the date range for the data
    start_date = (datetime.today() - timedelta(days=lookback_window*2)).strftime('%Y-%m-%d')
    end_date = datetime.today().strftime('%Y-%m-%d')
    
    print(f"Scanning {len(ticker_list)} tickers for low IV...")
    
    for stock_ticker in tqdm(ticker_list):
        try:
            # Pull the relevant stock data
            data = get_stock_data(client, stock_ticker, start_date, end_date)
            time.sleep(12.1)
            if data.empty or len(data) < lookback_window:
                continue
                
            # Pull the strike interval using near the money strikes
            spot_price = yf.Ticker(stock_ticker).fast_info.last_price
            strike_interval = get_strike_interval(client, stock_ticker, spot_price)
            time.sleep(12.1)
            if pd.isna(strike_interval):
                continue
                
            # Calculate the ATM IV
            data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type=op_type)
            
            # Pull the data from the lookback window and continue if more than 25% of the data is missing
            data = data.tail(lookback_window)
            if np.sum(data[op_type + '_ATM_IV'].isnull()) > np.round(0.25*lookback_window):
                continue
            
            # Calculate the ATM IV z-score based on the lookback window    
            iv_current = data.iloc[-1][op_type + '_ATM_IV']
            iv_mean = data[op_type + '_ATM_IV'].mean()
            iv_std = data[op_type + '_ATM_IV'].std()
            if iv_std == 0: 
                continue
            z_score = (iv_current - iv_mean) / iv_std
                
            results.append({
                'Ticker': stock_ticker,
                'Price': np.round(data.close.iloc[-1], 2),
                'Current IV': np.round(iv_current * 100, 2),
                'Mean IV': np.round(iv_mean * 100, 2),
                'IV z-score': np.round(z_score, 2),
                'Reference Date': data.index[-1]
            })
            
        except Exception as e:
            print(f"Error on {stock_ticker}: {e}")
            
    results = pd.DataFrame(results)
    if not results.empty:
        results = results.sort_values(by='IV z-score', ascending=True)
        
    return results

#===========================================================================================
# Function to generate current IV - RV spread z-scores for a list of tickers
#===========================================================================================
def get_current_spread_z_scores(client, ticker_list, lookback_window=126, rf=0.0414, op_type='C'):
    """
    Scans a list of tickers returns their current IV - RV spread z-score.
    """
    results = []
    
    # Define the date range for the data
    start_date = (datetime.today() - timedelta(days=lookback_window*2)).strftime('%Y-%m-%d')
    end_date = datetime.today().strftime('%Y-%m-%d')
    
    print(f"Scanning {len(ticker_list)} tickers for low volatility risk premium...")
    
    for stock_ticker in tqdm(ticker_list):
        try:
            # Pull the relevant stock data
            data = get_stock_data(client, stock_ticker, start_date, end_date)
            time.sleep(12.1)
            if data.empty or len(data) < lookback_window:
                continue
                
            # Pull the strike interval using near the money strikes
            spot_price = yf.Ticker(stock_ticker).fast_info.last_price
            strike_interval = get_strike_interval(client, stock_ticker, spot_price)
            time.sleep(12.1)
            if pd.isna(strike_interval):
                continue

            # Calculate realized volatility
            data = calculate_realized_vol(data, window=30)
            # Calculate the ATM IV
            data = create_ATM_IV_column(client, stock_ticker, data, rf=rf, dte=30, strike_interval=strike_interval, option_type=op_type)
            
            # Calculate the spread (IV - RV)
            data['vol_spread'] = data[op_type + '_ATM_IV'] - data['realized_volatility']
            
            # Pull the data from the lookback window and continue if more than 25% of the data is missing
            data = data.tail(lookback_window)
            if np.sum(data['vol_spread'].isnull()) > np.round(0.25*lookback_window):
                continue
            
            # Calculate the spread z-score based on the lookback window  
            current_spread = data.iloc[-1]['vol_spread']
            spread_mean = data['vol_spread'].mean()
            spread_std = data['vol_spread'].std()
            if spread_std == 0: 
                continue
            z_score = (current_spread - spread_mean) / spread_std
            
            results.append({
                'Ticker': stock_ticker,
                'Price': np.round(data.close.iloc[-1], 2),
                'IV': np.round(data.iloc[-1][op_type + '_ATM_IV'] * 100, 2),
                'RV': np.round(data.iloc[-1]['realized_volatility'] * 100, 2),
                'Spread': np.round(current_spread * 100, 2),
                'Spread Mean': np.round(spread_mean * 100, 2),
                'Spread z-score': np.round(z_score, 2),
                'Reference Date': data.index[-1]
            })
            
        except Exception as e:
            print(f"Error on {stock_ticker}: {e}")
                    
    results = pd.DataFrame(results)
    if not results.empty:
        results = results.sort_values(by='Spread z-score', ascending=True)
        
    return results
