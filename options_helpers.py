#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Options Analysis Helper Functions
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import calendar
from datetime import date, timedelta, datetime
from py_vollib.black_scholes_merton import implied_volatility
from py_vollib.black_scholes.greeks.analytical import delta, gamma, theta, vega
import yfinance as yf
import warnings
import time
    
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
# Function to build the option ticker
#===========================================================================================
def get_monthly_contract_exp(year, month):
    """
    Calculates the date of the third Friday of a given month.
    """
    # Find the 1st of the month
    d = date(year, month, 1)
    # Find days to the first Friday
    days_to_friday = (calendar.FRIDAY - d.weekday() + 7) % 7
    # Add 14 days to get the third Friday
    exp_date = d + timedelta(days=days_to_friday + 14)
    
    return exp_date

#===========================================================================================
# Function to calculate the IV using the Black-Scholes model
#===========================================================================================
def calculate_IV(client, option_ticker, as_of_date, stock_price, strike_price, expiration_date, rf, option_type='c'):
    """
    Calculates the IV for one contract using the Black-Scholes model.
    """
    try:
        # Get the option's price for the given day
        agg = client.get_aggs(option_ticker, 1, "day", as_of_date, as_of_date)
        if not agg:
            return np.nan, np.nan # No price data for this option on this day
        option_price = agg[0].close
        
        # Calculate time to expiration
        as_of_date_obj = datetime.strptime(as_of_date, "%Y-%m-%d").date()
        dte = (expiration_date - as_of_date_obj).days
        if dte <= 0:
            return np.nan, np.nan # Option has already expired
        t = dte / 365.25
        
        # Calculate IV using the Black-Scholes model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            iv = implied_volatility.implied_volatility(
                price=option_price,
                S=stock_price,
                K=strike_price,
                t=t,
                r=rf,
                q=0.0,
                flag=option_type
            )
        return option_price, iv

    except Exception:
        return np.nan, np.nan

#===========================================================================================
# Function to calculate the IV using the Black-Scholes model
# Guesses the nearest 5 strike prices to the given stock price
#===========================================================================================
def calculate_ATM_IV(client, stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=5, strike_interval=1):
    """
    Calculates the average ATM IV by manually fetching each contract's price 
    and using the Black-Scholes model. Guesses are used for the  5 nearest 
    strike prices to the given stock price.
    """
    
    # Round the stock price to the nearest strike interval to find the center
    center_strike = round(stock_price / strike_interval) * strike_interval
    # Generate a list of strikes
    atm_strikes = []
    half_strikes = num_strikes // 2
    for i in range(-half_strikes, half_strikes + 1):
        strike = center_strike + (i * strike_interval)
        if strike > 0:
            atm_strikes.append(strike)
    
    # Check each strike
    iv_list = []
    exp_date_obj = datetime.strptime(expiration_date, "%Y-%m-%d").date()
    for strike in atm_strikes:
        # Build the ticker
        ticker = build_option_ticker(stock_ticker, expiration_date, 'C', strike)
        
        # Calculate IV
        option_price, iv = calculate_IV(
            client=client,
            option_ticker=ticker,
            as_of_date=as_of_date,
            stock_price=stock_price,
            strike_price=strike,
            expiration_date=exp_date_obj,
            rf=rf,
            option_type='c'
        )
        if not pd.isna(iv):
            iv_list.append(iv)
            
    if not iv_list:
        print(f"No valid IVs found for {as_of_date} / {expiration_date}")
        return np.nan
        
    return np.mean(iv_list)
    

#===========================================================================================
# Function to interpolate the IV for a given date (to better estimate monthly IV)
#===========================================================================================
def interpolate_IV(client, stock_ticker, calculation_date, stock_price, rf, target_maturity_days=30):
    """
    Calculates the synthetic, constant-maturity IV for a single day
    by interpolating variance between the two bracketing expirations.
    """
    try:
        # Get the standard monthly contract expiration of the current month
        exp_date_1 = get_monthly_contract_exp(calculation_date.year, calculation_date.month)
        # Get the standard monthly contract expiration of the next month
        next_month_day1 = (calculation_date.replace(day=1) + timedelta(days=32)).replace(day=1)
        exp_date_2 = get_monthly_contract_exp(next_month_day1.year, next_month_day1.month)
        
        # Check if today is past this month's expiration
        if calculation_date >= exp_date_1:
            T1_date = exp_date_2
            # Get the the expiration date for the month after next
            subsequent_month_day1 = (next_month_day1.replace(day=1) + timedelta(days=32)).replace(day=1)
            T2_date = get_monthly_contract_exp(subsequent_month_day1.year, subsequent_month_day1.month) 
        else:
            # Today is before T1
            T1_date = exp_date_1
            T2_date = exp_date_2
            
        # Calculate DTE for T1 and T2
        DTE_1 = (T1_date - calculation_date).days
        DTE_2 = (T2_date - calculation_date).days
        
        # Convert date objects to ISO strings for the API call
        T1_date_str = T1_date.isoformat()
        T2_date_str = T2_date.isoformat()
        calc_date_str = calculation_date.isoformat()
        
        # If the near-term contract is too close (e.g., < 7 days), its 
        # IV is unstable.Just "roll" and use IV from next-term contract.
        if DTE_1 < 7:
            iv_2 = calculate_ATM_IV(client, stock_ticker, calc_date_str, T2_date_str, stock_price, rf)
            return iv_2
        
        # Handle exact match (standard monthly contract expires a month from today)
        if DTE_1 == target_maturity_days:
            mean_iv = calculate_ATM_IV(client, stock_ticker, calc_date_str, T1_date_str, stock_price, rf)
            return mean_iv
        
        # Get IV for T1 and T2
        iv_1 = calculate_ATM_IV(client, stock_ticker, calc_date_str, T1_date_str, stock_price, rf)
        iv_2 = calculate_ATM_IV(client, stock_ticker, calc_date_str, T2_date_str, stock_price, rf)
        
        # Failed to get IV for one of the legs
        if pd.isna(iv_1):
            print(f'Failed to get IV for {stock_ticker} contract with expiration {T1_date}')
            return np.nan
        elif pd.isna(iv_2):
            print(f'Failed to get IV for {stock_ticker} contract with expiration {T2_date}')
            return np.nan

        # Perform the linear interpolation on Variance
        var_1, var_2 = iv_1 ** 2, iv_2 ** 2
        w_1 = (DTE_2 - target_maturity_days) / (DTE_2 - DTE_1)
        w_2 = (target_maturity_days - DTE_1) / (DTE_2 - DTE_1)
        interpolated_var = (w_1 * var_1) + (w_2 * var_2)
        
        # Convert back to Volatility (IV)
        interpolated_iv = np.sqrt(interpolated_var)
        
        return interpolated_iv

    except Exception as e:
        print(f"Error interpolating on {calculation_date}: {e}")
        return np.nan     
    
#===========================================================================================
# Get the current option chain for a given underlying
#===========================================================================================     
def get_option_chain(client, stock_ticker, expiration_date):
   """
   Fetches the full options chain snapshot for a specific expiration.
   This provides live bid/ask and IV data.
   """
   print(f"Fetching chain for {stock_ticker} expiring {expiration_date}...")
   try:
       # Pull the option chain
       chain = client.list_snapshot_options_chain(
           underlying_asset=stock_ticker,
           params={"expiration_date": expiration_date, "limit": 1000}
       )
       all_contracts = [c for c in chain]
       return all_contracts
   
   except Exception as e:
       print(f"Error fetching chain: {e}")
       return []   

#===========================================================================================
# Process the current option chain for a given underlying
#===========================================================================================     
def process_option_chain(chain_data, stock_price):
    """
    Processes a list of raw contract snapshots into a clean DataFrame
    with mid-price, intrinsic, and extrinsic values.
    """
    processed_contracts = []
    for contract in chain_data:
        # Get live quote or last trade
        if contract.last_quote:
            bid = contract.last_quote.bid
            ask = contract.last_quote.ask
            mid_price = (bid + ask) / 2
        elif contract.last_trade:
            mid_price = contract.last_trade.price
        else:
            continue

        # Pull the contract type and strike
        strike = contract.details.strike_price
        contract_type = contract.details.contract_type
        
        # Calculate intrinsic value
        if contract_type == 'call':
            intrinsic_val = max(0, stock_price - strike)
        elif contract_type == 'put':
            intrinsic_val = max(0, strike - stock_price)
        else:
            continue
            
        # Calculate 3xtrinsic value
        extrinsic_val = mid_price - intrinsic_val

        processed_contracts.append({
            "strike": strike,
            "type": contract_type,
            "mid_price": mid_price,
            "iv": contract.greeks.implied_volatility if contract.greeks else np.nan,
            "intrinsic_value": intrinsic_val,
            "extrinsic_value": extrinsic_val
        })
        
    # Convert the processed contracts to a dataframe
    df = pd.DataFrame(processed_contracts).sort_values(by="strike").dropna()
    
    return df

#===========================================================================================
# Get the end of day option chain for a given underlying
# Guesses are used for option tickers in order to use the free tier for Massive's API 
#===========================================================================================    
def get_EOD_volatility_smile_data(client, stock_ticker, expiration_date, stock_price, as_of_date, rf, num_strikes=41, strike_interval=1):
    """
    "Guesses-and-checks" a wide range of strikes to pull the EOD option data.
    Calculates the implied volatility for each contract using the Black-Scholes model
    """
    print(f"Calculating EOD volatility smile for {expiration_date}...")
    
    # Round the stock price to the nearest strike interval to find the center
    center_strike = round(stock_price / strike_interval) * strike_interval
    # Generate a list of strikes
    atm_strikes = []
    half_strikes = num_strikes // 2
    for i in range(-half_strikes, half_strikes + 1):
        strike = center_strike + (i * strike_interval)
        if strike > 0:
            atm_strikes.append(strike)
    
    iv_data = []
    exp_date_obj = datetime.strptime(expiration_date, "%Y-%m-%d").date()
    
    # Calculate the implied volatility for each strike (both call and put)
    print(f"Checking {len(atm_strikes)} guessed strikes...")
    for strike in atm_strikes:
        # Check Calls
        ticker = build_option_ticker(stock_ticker, expiration_date, 'C', strike)
        call_price, call_iv = calculate_IV(client, ticker, as_of_date.isoformat(), stock_price, strike, exp_date_obj, rf, 'c')
        if not pd.isna(call_iv):
            print(f"Call: Calculated IV for strike {strike}")
            iv_data.append({"strike": strike, "price": call_price, "iv": call_iv, "type": "call"})
        
        time.sleep(12.05)
            
        # Check Puts
        ticker = build_option_ticker(stock_ticker, expiration_date, 'P', strike)
        put_price, put_iv = calculate_IV(client, ticker, as_of_date.isoformat(), stock_price, strike, exp_date_obj, rf, 'p')
        if not pd.isna(put_iv):
            print(f"Put: Calculated IV for strike {strike}")
            iv_data.append({"strike": strike, "price": put_price, "iv": put_iv, "type": "put"})
            
        time.sleep(12.05)

    return pd.DataFrame(iv_data)

#===========================================================================================
# Function to clculate the greeks and add them to an options dataframe
#===========================================================================================
def add_greeks(options_df, stock_price, as_of_date, expiration_date, rf):
    """
    Takes a DataFrame containing 'iv', 'strike', and 'type' and adds 
    Delta, Gamma, Theta, and Vega columns.
    """

    print("Calculating Greeks...")
    
    # Convert the expiration date to a datetime object
    if isinstance(expiration_date, str):
        exp_date_obj = datetime.strptime(expiration_date, "%Y-%m-%d").date()
    else:
        exp_date_obj = expiration_date
    # Convert the as of date to a datetime object
    if isinstance(as_of_date, str):
        as_of_date_obj = datetime.strptime(as_of_date, "%Y-%m-%d").date()
    else:
        as_of_date_obj = as_of_date

    # Calculate the time to maturity
    dte = (exp_date_obj - as_of_date_obj).days
    t = dte / 365.25

    # Define the lists for the greeks
    deltas, gammas, thetas, vegas = [], [], [], []

    # Calculate the greeks for each contract
    for index, row in options_df.iterrows():
        try:
            # Pull the contract type
            flag = 'c' if row['type'] == 'call' else 'p'
            
            # Calculate the greeks
            d = delta(flag, stock_price, row['strike'], t, rf, row['iv'])
            g = gamma(flag, stock_price, row['strike'], t, rf, row['iv'])
            th = theta(flag, stock_price, row['strike'], t, rf, row['iv'])
            v = vega(flag, stock_price, row['strike'], t, rf, row['iv'])
            
            deltas.append(d)
            gammas.append(g)
            thetas.append(th)
            vegas.append(v)
            
        except Exception:
            deltas.append(np.nan)
            gammas.append(np.nan)
            thetas.append(np.nan)
            vegas.append(np.nan)

    # Add columns to DataFrame
    options_df['delta'] = deltas
    options_df['gamma'] = gammas
    options_df['theta'] = thetas
    options_df['vega'] = vegas
    
    return options_df

#===========================================================================================
# Function to get the next n monthly expiration dates
#===========================================================================================
def get_monthly_exps(start_date, n=6):
    """
    Generates the next n monthly (3rd Friday) expiration dates.
    """
    exps = []
    current_date = start_date
    
    # Generate the expiration dates for the next n months
    for i in range(n):
        # Move to the 1st of the next month using a simple 32-day jump
        next_month = (current_date.replace(day=1) + timedelta(days=32)).replace(day=1)
        
        # Calculate 3rd Friday
        days_to_friday = (calendar.FRIDAY - next_month.weekday() + 7) % 7
        third_friday = next_month + timedelta(days=days_to_friday + 14)
        
        exps.append(third_friday)
        current_date = third_friday
        
    return exps

#===========================================================================================
# Function to get the option chain from Yahoo Finance for given underlying and expiration
#===========================================================================================
def get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=5):
    """
    Pulls the current options chain for a single expiration using yfinance.
    
    Data quality for options (IV/Greeks inputs) is often poor.
    
    :returns: pandas DataFrame containing IV, price, strike, and type.
    """
    print(f"Fetching current option chain via yfinance for {stock_ticker} expiring {expiration_date}...")
    
    # Create a ticker object and pull the option chain for the specified date
    ticker = yf.Ticker(stock_ticker)
    chain_data = ticker.option_chain(expiration_date)
    
    # Calculate time 't' for the Black-Scholes model
    expiration_date = datetime.strptime(expiration_date, "%Y-%m-%d").date()
    dte = (expiration_date - as_of_date).days
    t = dte / 365.25
    
    # Separate calls and puts
    calls = chain_data.calls
    puts = chain_data.puts

    # Combine and process calls and puts
    option_data = []
    for df, option_type in [(calls, 'call'), (puts, 'put')]:
        for index, row in df.iterrows():
            
            # Use the mid price given as (bid + ask)/2 for the option price for better IV accuracy
            mid_price = (row['bid'] + row['ask']) / 2
            
            if mid_price <= 0 or pd.isna(row['impliedVolatility']):
                 continue

            option_data.append({
                "strike": row['strike'],
                "type": option_type,
                "price": mid_price,
                "iv": row['impliedVolatility']
            })

    # Convert to DataFrame
    option_data = pd.DataFrame(option_data).sort_values(by="strike").dropna()
    
    # Round the stock price to the nearest strike interval to find the center
    center_strike = round(stock_price / strike_interval) * strike_interval
    
    # Keep n strikes around the current stock price
    strikes = []
    half_strikes = num_strikes // 2
    for i in range(-half_strikes, half_strikes + 1):
        strike = center_strike + (i * strike_interval)
        if strike > 0:
            strikes.append(strike)
    option_data = option_data[option_data['strike'].isin(strikes)]
            
    # Add the Greeks to the dataframe
    option_data = add_greeks(option_data, stock_price, as_of_date, expiration_date, rf)
    
    return option_data

#===========================================================================================
# Function to create a 2x2 grid of plots with greeks and IV for a given underlying and expiration
#===========================================================================================
def plot_greeks_grid(option_data, stock_price, as_of_date, expiration_date, ticker):
    """
    Generates the 2x2 grid plot for a single expiration date.
    
    :param df: DataFrame containing 'strike', 'iv', 'delta', 'theta', 'vega', 'theta_vega_ratio'
    """
    # Create the 2x2 subplot grid
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex=True)
    plt.subplots_adjust(hspace=0.3, wspace=0.2)
    fig.suptitle(f'{ticker} (As of: {as_of_date}, Expiration: {expiration_date}, Stock Price: ${stock_price:.2f})', fontsize=18)
    
    # Separate Calls and Puts
    calls = option_data[option_data['type'] == 'call']
    puts = option_data[option_data['type'] == 'put']
    
    # Helper to plot the ATM line
    for ax in axes.flat:
        ax.axvline(stock_price, color='black', linestyle='--', linewidth=0.8)
        ax.grid(True, axis='y', alpha=0.5)

    # 1. IV vs Strike - TOP LEFT
    ax00 = axes[0, 0]
    ax00.plot(calls['strike'], calls['iv'] * 100, 'o', color='#122599', label='Calls')
    ax00.plot(puts['strike'], puts['iv'] * 100, 'o', color='#c4430a', label='Puts')
    ax00.set_title('Implied Volatility', fontsize=16)
    ax00.set_ylabel('IV (%)', fontsize=14)
    ax00.legend(loc='upper right')
    
    # 2. Delta vs Strike - TOP RIGHT
    ax01 = axes[0, 1]
    ax01.plot(calls['strike'], calls['delta'], 'o', color='#122599', label='Calls')
    ax01.plot(puts['strike'], puts['delta'], 'o', color='#c4430a', label='Puts')
    ax01.set_title('Delta (Risk Exposure)', fontsize=16)
    ax01.set_ylabel('Delta', fontsize=14)
    ax01.axhline(0.50, color='green', linestyle=':', label='+0.50')
    ax01.axhline(-0.50, color='purple', linestyle=':', label='-0.50')
    ax01.legend(loc='lower left')

    # 3. |Theta| vs Strike - BOTTOM LEFT
    ax10 = axes[1, 0]
    ax10.plot(calls['strike'], -calls['theta'], 'o', color='#122599', label='Calls')
    ax10.plot(puts['strike'], -puts['theta'], 'o', color='#c4430a', label='Puts')
    ax10.set_title('Theta (Daily Value Loss)', fontsize=16)
    ax10.set_ylabel('|Theta|', fontsize=14)
    ax10.set_xlabel('Strike Price', fontsize=14)
    ax10.legend(loc='upper right')

    # 4. |Theta/Vega| Ratio vs Strike - BOTTOM RIGHT 
    calls['theta_vega_ratio'] = (calls['theta']/calls['vega']).abs()
    puts['theta_vega_ratio'] = (puts['theta']/puts['vega']).abs()
    ax11 = axes[1, 1]
    ax11.plot(calls['strike'], calls['theta_vega_ratio'], 'o', color='#122599', label='Calls')
    ax11.plot(puts['strike'], puts['theta_vega_ratio'], 'o', color='#c4430a', label='Puts')
    ax11.set_title('Theta/Vega Ratio', fontsize=16)
    ax11.set_ylabel('|Theta/Vega| Ratio', fontsize=14)
    ax11.set_xlabel('Strike Price', fontsize=14)
    ax11.legend(loc='upper right')
    
    plt.tight_layout()
    
    return fig

#===========================================================================================
# Function to create a plot of price vs strike for several expirations
#===========================================================================================
def plot_price(option_data, as_of_date, stock_price, ticker):
    """
    Plots the absolute price of calls and puts against strike price.
    This visualizes the premium distribution and market probabilities.
    """
    
    # Separate the calls and puts
    call_df = option_data[option_data['type'] == 'call']
    put_df = option_data[option_data['type'] == 'put']
    
    # Set up the colors and markers
    exps = sorted(option_data['expiration'].unique())
    colors = plt.cm.plasma(np.linspace(0, 1, len(exps)))
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), sharey=True)
    
    # Plot for calls
    ax_call = axes[0]
    for i, exp in enumerate(exps):
        data = call_df[(call_df['expiration'] == exp)]
        ax_call.plot(data['strike'], data['price'], marker='o', linestyle='-', color=colors[i], label=f'{exp}')
    ax_call.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
    ax_call.set_title(f'{ticker} Calls Price vs Strike (As of {as_of_date})', fontsize=16)
    ax_call.set_ylabel('Price', fontsize=14)
    ax_call.set_xlabel('Strike', fontsize=14)
    ax_call.legend(loc='upper right')
    ax_call.grid(True, axis='y', alpha=0.5)

    # Plot for puts
    ax_put = axes[1]
    for i, exp in enumerate(exps):
        data = put_df[(put_df['expiration'] == exp)]
        ax_put.plot(data['strike'], data['price'], marker='o', linestyle='-', color=colors[i], label=f'{exp}')
    ax_put.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
    ax_put.set_title(f'{ticker} Puts Price vs Strike (As of {as_of_date})', fontsize=16)
    ax_put.set_ylabel('Price', fontsize=14)
    ax_put.set_xlabel('Strike', fontsize=14)
    ax_put.legend(loc='upper left')
    ax_put.grid(True, axis='y', alpha=0.5)
    
    plt.tight_layout()
    
    return fig
    