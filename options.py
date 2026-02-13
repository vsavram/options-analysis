#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Options Pricing

This is a tool that analyzes options for public equities
"""

import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from polygon import RESTClient
import yfinance as yf
from datetime import datetime, date
from py_vollib.black_scholes_merton import implied_volatility
import warnings
from tqdm import tqdm

from stock_helpers import (
    get_stock_data, 
    get_current_stock_price, 
    get_EOD_stock_price
)
from options_helpers import (
    interpolate_IV,
    get_option_chain, 
    process_option_chain, 
    get_EOD_volatility_smile_data,
    add_greeks, 
    get_monthly_exps, 
    get_yfinance_option_chain,
    plot_greeks_grid,
    plot_price
)

# Connect to Massive (Polygon)
load_dotenv()
client = RESTClient(os.getenv("API_KEY"))

# Risk-free rate (based on current 3-month T-bill)
rf = 0.0396

#===========================================================================================
# Historical Implied Volatility
#===========================================================================================
   
# Pull the relevant stock data for Tesla
stock_df = get_stock_data(client, 'TSLA', '2015-06-01', '2025-10-01')

# Calculate the interpolated mean IV for each day from call options
print(f"Calculating 30-day interpolated IV for each day...")
iv_results = []
with warnings.catch_warnings():
    warnings.simplefilter("ignore") # Suppress convergence warnings
    for calc_date, row in tqdm(stock_df.iterrows(), total=len(stock_df)):
        
        # Calculate the interpolated mean IV
        avg_iv = interpolate_IV(
            client, 
            stock_ticker='TSLA',
            calculation_date=calc_date, 
            stock_price=row['close'], 
            rf=rf,
            target_maturity_days=30
        )
        iv_results.append({'date': calc_date, 'avg_iv': avg_iv})
        
# Process and Plot Results
iv_df = pd.DataFrame(iv_results).set_index('date')
iv_df = iv_df.dropna() 

# Plot implied volatility
plt.figure(figsize=(14, 7))
plt.plot(iv_df.index, iv_df['avg_iv'] * 100, color='blue')
plt.title('Tesla 30-Day Constant Maturity Implied Volatility', size=16)
plt.ylabel('Implied Volatility (%)', fontsize=16)
plt.xlabel('Date', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend()
plt.grid(True)
plt.show()

#===========================================================================================
# Volatility Smile and Extrinsic Value
#===========================================================================================

# Define the inputs
stock_ticker = 'TSLA'
expiration_date = '2026-01-16'
rf = 0.0396

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

# Get the EOD option data (both calls and puts)
iv_data = get_EOD_volatility_smile_data(client, stock_ticker, expiration_date, stock_price, as_of_date, rf)

# Separate the calls and puts
calls_df = iv_data[iv_data['type'] == 'call'].copy()
puts_df = iv_data[iv_data['type'] == 'put'].copy()

# Plot the volatility smile
plt.figure(figsize=(14, 7))
plt.plot(calls_df['strike'], calls_df['iv'] * 100, 'o', label='Calls', color='#122599')
plt.plot(puts_df['strike'], puts_df['iv'] * 100, 'o', label='Puts', color='#c4430a')
plt.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
plt.title(f'{stock_ticker} EOD Volatility Smile (As of Date: {as_of_date}, Expiration: {expiration_date})', fontsize=16)
plt.ylabel('Implied Volatility (%)', fontsize=16)
plt.xlabel('Strike Price', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='lower left', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(f'plots/options/{stock_ticker}_volatility_smile_({as_of_date},{expiration_date}).png', bbox_inches='tight')
plt.show()   

# Calculate the extrinsic value for the call options
calls_df['intrinsic_value'] = [max(0, x) for x in (stock_price - calls_df['strike'])]
calls_df['extrinsic_value']  = calls_df['price'] - calls_df['intrinsic_value']
# Calculate the extrinsic value for the put options
puts_df['intrinsic_value'] = [max(0, x) for x in (puts_df['strike'] - stock_price)]
puts_df['extrinsic_value'] = puts_df['price'] - puts_df['intrinsic_value']
            
# Plot extrinsic value as a function of strike
plt.figure(figsize=(14, 7))
plt.plot(calls_df['strike'], calls_df['extrinsic_value'], 'o', label='Calls', color='#122599')
plt.plot(puts_df['strike'], puts_df['extrinsic_value'], 'o', label='Puts', color='#c4430a')
plt.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
plt.title(f'{stock_ticker} Extrinsic Value (As of Date: {as_of_date}, Expiration: {expiration_date})', fontsize=16)
plt.ylabel('Extrinsic Value', fontsize=16)
plt.xlabel('Strike Price', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='upper left', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(f'plots/options/{stock_ticker}_extrinsic_value_({as_of_date},{expiration_date}).png', bbox_inches='tight')
plt.show() 


# Define the inputs
stock_ticker = 'NVDA'
expiration_date = '2026-01-16'
rf = 0.0396

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

# Get the EOD option data (both calls and puts)
iv_data = get_EOD_volatility_smile_data(client, stock_ticker, expiration_date, stock_price, as_of_date, rf, num_strikes=41, strike_interval=1)

# Separate the calls and puts
calls_df = iv_data[iv_data['type'] == 'call'].copy()
puts_df = iv_data[iv_data['type'] == 'put'].copy()

# Plot the volatility smile
plt.figure(figsize=(14, 7))
plt.plot(calls_df['strike'], calls_df['iv'] * 100, 'o', label='Calls', color='#122599')
plt.plot(puts_df['strike'], puts_df['iv'] * 100, 'o', label='Puts', color='#c4430a')
plt.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
plt.title(f'{stock_ticker} EOD Volatility Smile (As of Date: {as_of_date}, Expiration: {expiration_date})', fontsize=16)
plt.ylabel('Implied Volatility (%)', fontsize=16)
plt.xlabel('Strike Price', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='upper right', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(f'plots/options/{stock_ticker}_volatility_smile_({as_of_date},{expiration_date}).png', bbox_inches='tight')
plt.show()   

# Calculate the extrinsic value for the call options
calls_df['intrinsic_value'] = [max(0, x) for x in (stock_price - calls_df['strike'])]
calls_df['extrinsic_value']  = calls_df['price'] - calls_df['intrinsic_value']
# Calculate the extrinsic value for the put options
puts_df['intrinsic_value'] = [max(0, x) for x in (puts_df['strike'] - stock_price)]
puts_df['extrinsic_value'] = puts_df['price'] - puts_df['intrinsic_value']
            
# Plot extrinsic value as a function of strike
plt.figure(figsize=(14, 7))
plt.plot(calls_df['strike'], calls_df['extrinsic_value'], 'o', label='Calls', color='#122599')
plt.plot(puts_df['strike'], puts_df['extrinsic_value'], 'o', label='Puts', color='#c4430a')
plt.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
plt.title(f'{stock_ticker} Extrinsic Value (As of Date: {as_of_date}, Expiration: {expiration_date})', fontsize=16)
plt.ylabel('Extrinsic Value', fontsize=16)
plt.xlabel('Strike Price', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='upper left', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(f'plots/options/{stock_ticker}_extrinsic_value_({as_of_date},{expiration_date}).png', bbox_inches='tight')
plt.show() 

#===========================================================================================
# Implied Volatility Against Time to Maturity
#===========================================================================================

# Define the inputs
stock_ticker = 'NVDA'
expiration_date = '2026-01-16'
rf = 0.0396

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

# Generate the monthly expiration dates
expirations = get_monthly_exps(as_of_date, n=6)

# Calculate the implied volatility for each term structure
print(f"Projected wait time: ~{len(expirations) * 3 * 12.1 / 60:.1f} minutes")
term_data = []
for exp_date in expirations:
    # Calculate time to maturity
    days_to_exp = (exp_date - as_of_date).days
    
    print(f"Calculating ATM IV for {exp_date} ({days_to_exp} days out)...")
    
    # Calculate the mean IV using 3 strikes (only need the ATM IV)
    iv = calculate_ATM_IV(
        client=client, 
        stock_ticker=stock_ticker, 
        as_of_date=as_of_date.isoformat(), 
        expiration_date=exp_date.isoformat(), 
        stock_price=stock_price, 
        rf=rf, 
        num_strikes=3,
        strike_interval=5
    )
    if not pd.isna(iv):
        term_data.append({"days_to_maturity": days_to_exp, "iv": iv, "expiration": exp_date})
    
    # Buffer between expirations due to API rate limiting (5 calls per minute)
    time.sleep(36.1)

term_data = pd.DataFrame(term_data)

# Plot IV against time to maturity
plt.figure(figsize=(14, 7))
plt.plot(term_data['days_to_maturity'], term_data['iv'] * 100, 'o-', markersize=7, linewidth=2, color='#122599')
plt.title(f'{stock_ticker} Term Structure of Volatility (As of {as_of_date})', fontsize=16)
plt.ylabel('ATM Implied Volatility (%)', fontsize=16)
plt.xlabel('Days to Maturity', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(f'plots/options/{stock_ticker}_term_structure_({as_of_date}).png', bbox_inches='tight')  
plt.show()


#===========================================================================================
# The Greeks - Delta, Gamma, Theta, Vega
#===========================================================================================

# Define the inputs
stock_ticker = 'TSLA'
expiration_date = '2026-01-16'
rf = 0.0396

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

# Get the EOD option data (both calls and puts)
iv_data = get_EOD_volatility_smile_data(client, stock_ticker, expiration_date, stock_price, as_of_date, rf)

# Separate the calls and puts
calls_df = iv_data[iv_data['type'] == 'call'].copy()
puts_df = iv_data[iv_data['type'] == 'put'].copy()

# Calculate the greeks
calls_df = add_greeks(calls_df, stock_price, as_of_date, expiration_date, rf)
puts_df = add_greeks(puts_df, stock_price, as_of_date, expiration_date, rf)

# Delta vs Strike
plt.figure(figsize=(14, 7))
plt.plot(calls_df['strike'], calls_df['delta'] * 100, 'o', markersize=7, label='Calls', color='#122599')
plt.plot(puts_df['strike'], puts_df['delta'] * 100, 'o', markersize=7, label='Puts', color='#c4430a')
plt.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
plt.title(f'{stock_ticker} Delta (As of Date: {as_of_date}, Expiration: {expiration_date})', fontsize=16)
plt.ylabel('Delta', fontsize=16)
plt.xlabel('Strike Price', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='center left', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(f'plots/options/{stock_ticker}_delta_vs_strike_({as_of_date},{expiration_date}).png', bbox_inches='tight')
plt.show()

# Gamma vs Strike
plt.figure(figsize=(14, 7))
plt.plot(calls_df['strike'], calls_df['gamma'] * 100, 'o', markersize=7, label='Calls', color='#122599')
plt.plot(puts_df['strike'], puts_df['gamma'] * 100, 'o', markersize=7, label='Puts', color='#c4430a')
plt.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
plt.title(f'{stock_ticker} Gamma (As of Date: {as_of_date}, Expiration: {expiration_date})', fontsize=16)
plt.ylabel('Gamma', fontsize=16)
plt.xlabel('Strike Price', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='lower right', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(f'plots/options/{stock_ticker}_gamma_vs_strike_({as_of_date},{expiration_date}).png', bbox_inches='tight')
plt.show()  

# Calculate the Theta/Vega ratio (high is good for selling, low is good for buying)
calls_df['theta_vega_ratio'] = np.abs(calls_df['theta']/calls_df['vega'])
puts_df['theta_vega_ratio'] = np.abs(puts_df['theta']/puts_df['vega'])

# Theta/Vega Ratio vs Strike
plt.figure(figsize=(14, 7))
plt.plot(calls_df['strike'], calls_df['theta_vega_ratio'] * 100, 'o', markersize=7, label='Calls', color='#122599')
plt.plot(puts_df['strike'], puts_df['theta_vega_ratio'] * 100, 'o', markersize=7, label='Puts', color='#c4430a')
plt.axvline(stock_price, color='black', linestyle='--', label=f'Stock Price (${stock_price:.2f})')
plt.title(f'{stock_ticker} Theta/Vega Ratio (As of Date: {as_of_date}, Expiration: {expiration_date})', fontsize=16)
plt.ylabel('|Theta/Vega| Ratio', fontsize=16)
plt.xlabel('Strike Price', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='center right', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig(f'plots/options/{stock_ticker}_Theta_Vega_Ratio_vs_strike_({as_of_date},{expiration_date}).png', bbox_inches='tight')
plt.show()  


#===========================================================================================
# Optimal Long Positions Based on Greeks
#===========================================================================================

exp_date_list = ['2025-12-12', '2025-12-19', '2025-12-26']
rf = 0.0414

########
# Tesla
########

stock_ticker = 'TSLA'

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

for expiration_date in exp_date_list:
    # Get the EOD option data (both calls and puts)
    option_data = get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=5)
    
    # Generate plots for IV and the Greeks
    option_plots = plot_greeks_grid(option_data, stock_price, as_of_date.isoformat(), expiration_date, stock_ticker)
    option_plots.savefig(f'plots/options/greeks_grids/{stock_ticker}_Greeks_Grid_({as_of_date},{expiration_date}).png', bbox_inches='tight')

########
# Nvidia
########

stock_ticker = 'NVDA'

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

for expiration_date in exp_date_list: 
    # Get the EOD option data (both calls and puts)
    option_data = get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=2.5)
    
    # Generate plots for IV and the Greeks
    option_plots = plot_greeks_grid(option_data, stock_price, as_of_date.isoformat(), expiration_date, stock_ticker)
    option_plots.savefig(f'plots/options/greeks_grids/{stock_ticker}_Greeks_Grid_({as_of_date},{expiration_date}).png', bbox_inches='tight')

########
# CoreWeave
########

stock_ticker = 'CRWV'

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

for expiration_date in exp_date_list: 
    # Get the EOD option data (both calls and puts)
    option_data = get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=1)
    
    # Generate plots for IV and the Greeks
    option_plots = plot_greeks_grid(option_data, stock_price, as_of_date.isoformat(), expiration_date, stock_ticker)
    option_plots.savefig(f'plots/options/greeks_grids/{stock_ticker}_Greeks_Grid_({as_of_date},{expiration_date}).png', bbox_inches='tight')

########
# Circle
########

stock_ticker = 'CRCL'

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

for expiration_date in exp_date_list:
    # Get the EOD option data (both calls and puts)
    option_data = get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=1)
    
    # Generate plots for IV and the Greeks
    option_plots = plot_greeks_grid(option_data, stock_price, as_of_date.isoformat(), expiration_date, stock_ticker)
    option_plots.savefig(f'plots/options/greeks_grids/{stock_ticker}_Greeks_Grid_({as_of_date},{expiration_date}).png', bbox_inches='tight')
    
########
# Netflix
########

stock_ticker = 'NFLX'

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

for expiration_date in exp_date_list:
    # Get the EOD option data (both calls and puts)
    option_data = get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=0.5)
    
    # Generate plots for IV and the Greeks
    option_plots = plot_greeks_grid(option_data, stock_price, as_of_date.isoformat(), expiration_date, stock_ticker)
    option_plots.savefig(f'plots/options/greeks_grids/{stock_ticker}_Greeks_Grid_({as_of_date},{expiration_date}).png', bbox_inches='tight')
    
#===========================================================================================
# Price Curve
#===========================================================================================

exp_date_list = ['2025-12-12', '2025-12-19', '2025-12-26', '2026-01-02']

########
# Tesla
########

stock_ticker = 'TSLA'

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

# Pull the option chain for each expiration date
option_data = pd.DataFrame() 
for expiration_date in exp_date_list:
    print(f"Processing Expiration: {expiration_date}")
    # Pull the option chain for the given expiration
    data = get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=5)
    # Add the expiration date column
    data['expiration'] = expiration_date 
    # Concatenate the data to the main dataframe
    option_data = pd.concat([option_data, data], ignore_index=True)
 
# Generate the plots of price vs strike
price_plot = plot_price(option_data, as_of_date, stock_price, stock_ticker)
price_plot.savefig(f'plots/options/price/{stock_ticker}_Price_vs_Strike_({as_of_date}).png', bbox_inches='tight')
 
########
# Nvidia
########

stock_ticker = 'NVDA'

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

# Pull the option chain for each expiration date
option_data = pd.DataFrame() 
for expiration_date in exp_date_list:
    print(f"Processing Expiration: {expiration_date}")
    # Pull the option chain for the given expiration
    data = get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=5)
    # Add the expiration date column
    data['expiration'] = expiration_date 
    # Concatenate the data to the main dataframe
    option_data = pd.concat([option_data, data], ignore_index=True)
 
# Generate the plots of price vs strike
price_plot = plot_price(option_data, as_of_date, stock_price, stock_ticker)
price_plot.savefig(f'plots/options/price/{stock_ticker}_Price_vs_Strike_({as_of_date}).png', bbox_inches='tight')

########
# CoreWeave
########

stock_ticker = 'CRWV'

# Get the most recent EOD stock price and date
stock_price, as_of_date = get_EOD_stock_price(client, stock_ticker)

# Pull the option chain for each expiration date
option_data = pd.DataFrame() 
for expiration_date in exp_date_list:
    print(f"Processing Expiration: {expiration_date}")
    # Pull the option chain for the given expiration
    data = get_yfinance_option_chain(stock_ticker, as_of_date, expiration_date, stock_price, rf, num_strikes=20, strike_interval=5)
    # Add the expiration date column
    data['expiration'] = expiration_date 
    # Concatenate the data to the main dataframe
    option_data = pd.concat([option_data, data], ignore_index=True)
 
# Generate the plots of price vs strike
price_plot = plot_price(option_data, as_of_date, stock_price, stock_ticker)
price_plot.savefig(f'plots/options/price/{stock_ticker}_Price_vs_Strike_({as_of_date}).png', bbox_inches='tight')


