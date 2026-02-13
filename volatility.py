#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Volatility Analysis

This is an analysis of volatility including comparisons between expected and realized volatility.
The VIX, implied volatility from options prices, and realized volatility in equity markets are analyzed.
Volatility distributions, along with volatility patterns (e.g. mean reversion), are derived for investment strategies
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yfinance as yf
from scipy import stats

#===========================================================================================
# The VIX and Realized Volatility
#===========================================================================================

# Pull VIX and S&P 500 data
start_date, end_date = "2000-01-01", "2025-01-01"
vix = yf.download("^VIX", start=start_date, end=end_date, interval="1d")
vix = vix.droplevel('Ticker', axis=1)
spx = yf.download("^GSPC", start=start_date, end=end_date, interval="1d")
spx = spx.droplevel('Ticker', axis=1)

# Combine the VIX and S&P 500 data
data = pd.concat([vix['Close'], spx['Close']], axis=1).dropna()
data.columns = ['VIX', 'SPX']

# Compute daily log returns of S&P 500
data['SPX_Log_Return'] = np.log(data['SPX'] / data['SPX'].shift(1))

# Calculate the realized volatility (30 calendar days, annualized)
window=21
data['Realized_Vol_30d'] = data['SPX_Log_Return'].rolling(window=window).std() * np.sqrt(252) * 100

# Forward realized volatility (next 30 days)
data['Realized_Vol_30d_Forward'] = data['Realized_Vol_30d'].shift(-window)

# Drop rows with NA values
data = data.dropna()

print(f"Data from {data.index[0].date()} to {data.index[-1].date()}")
print(f"Rows: {len(data):,}")

# Regress future realized volatility on the VIX
x, y = data['VIX'], data['Realized_Vol_30d_Forward']
beta, alpha, r_value, p_value, std_err = stats.linregress(x, y)
r_squared = r_value**2

# Define the regression line
x_reg = np.array([0, 90])
y_reg = alpha + beta * x_reg

# VIX vs future 30-day realized volatility
plt.figure(figsize=(14, 7))
plt.plot(data['VIX'], data['Realized_Vol_30d_Forward'], 'o', markersize=5, color='black')
plt.plot([0, 90], [0, 90], '--', color='#122599', lw=2)
plt.plot(x_reg, y_reg, color='#c4430a', lw=2, label=f'RV = {beta:.3f} * VIX + {alpha:.2f}\n$R^2$ = {r_squared:.3f}')
plt.title(f'Realized Volatility vs VIX', fontsize=16)
plt.ylabel('30-Day Future Realized Volatility', fontsize=16)
plt.xlabel('CBOE VIX', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='lower right', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/volatility/Realized_Vol_vs_VIX.png', bbox_inches='tight')
plt.show()  

# VIX and realized volatility time-series
plt.figure(figsize=(14, 7))
plt.plot(data.index, data['VIX'], color='#122599', lw=2, label='VIX')
plt.plot(data.index, data['Realized_Vol_30d_Forward'], color='#c4430a', lw=2, label='Future 30d RV')
plt.title(f'VIX and Realized Volatility', fontsize=16)
plt.ylabel('Log Return Volatility (%)', fontsize=16)
plt.xlabel('Date', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='upper left', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/volatility/VIX_Realized_Vol_Time_Series.png', bbox_inches='tight')
plt.show()  

# Difference between VIX and realized volatility
data['VIX_RV_Difference'] = data['VIX'] - data['Realized_Vol_30d_Forward']
plt.figure(figsize=(14, 7))
plt.plot(data.index, data['VIX_RV_Difference'], color='#122599', lw=2)
plt.title(f'Difference between VIX and Realized Volatility', fontsize=16)
plt.ylabel('VIX - RV (%)', fontsize=16)
plt.xlabel('Date', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/volatility/VIX_Realized_Vol_Difference.png', bbox_inches='tight')
plt.show()

# Calculate the average difference between VIX and realized volatility
mean_diff = np.round(data['VIX_RV_Difference'].mean(), 2)
std_diff = np.round(data['VIX_RV_Difference'].std(), 2)
print(f'VIX - RV mean: {mean_diff}')
print(f'VIX - RV standard deviation: {std_diff}')
# Calculate the proportion of times the VIX exceeds realized volatility
percent_vix_larger = np.sum(data['VIX_RV_Difference'] > 0) / len(data) * 100
percent_rv_larger = 100 - percent_vix_larger
print(f'VIX > RV: {percent_vix_larger:.2f}%')
print(f'VIX < RV: {percent_rv_larger:.2f}%')

#===========================================================================================
# The VIX and Realized Volatility - Monthly Snapshot
#===========================================================================================

# Compute realized volatility for each month (non-overlapping)
monthly_rv = data['SPX_Log_Return'].resample('M').std() * np.sqrt(252) * 100

# Sample the VIX per month and shift the RV
data_monthly = pd.DataFrame({
    'VIX': data['VIX'].resample('M').last(),
    'RV_next_month': monthly_rv.shift(-1)
}).dropna()

print(f"Data from {data_monthly.index[0].date()} to {data_monthly.index[-1].date()}")
print(f"Rows: {len(data_monthly):,}")

# Regress future realized volatility on the VIX
x, y = data_monthly['VIX'], data_monthly['RV_next_month']
beta, alpha, r_value, p_value, std_err = stats.linregress(x, y)
r_squared = r_value**2

# Define the regression line
x_reg = np.array([0, 65])
y_reg = alpha + beta * x_reg

# VIX vs future 30-day realized volatility
plt.figure(figsize=(14, 7))
plt.plot(data_monthly['VIX'], data_monthly['RV_next_month'], 'o', markersize=5, color='black')
plt.plot([0, 65], [0, 65], '--', color='#122599', lw=2)
plt.plot(x_reg, y_reg, color='#c4430a', lw=2, label=f'RV = {beta:.3f} * VIX + {alpha:.2f}\n$R^2$ = {r_squared:.3f}')
plt.title(f'Realized Volatility vs VIX (Monthly)', fontsize=16)
plt.ylabel('Next Month Realized Volatility', fontsize=16)
plt.xlabel('CBOE VIX', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='lower right', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/volatility/Realized_Vol_vs_VIX_(Monthly).png', bbox_inches='tight')
plt.show()  

# VIX and realized volatility time-series
plt.figure(figsize=(14, 7))
plt.plot(data_monthly.index, data_monthly['VIX'], color='#122599', lw=2, label='VIX')
plt.plot(data_monthly.index, data_monthly['RV_next_month'], color='#c4430a', lw=2, label='Next Month RV')
plt.title(f'VIX and Realized Volatility (Monthly)', fontsize=16)
plt.ylabel('Log Return Volatility (%)', fontsize=16)
plt.xlabel('Date', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.legend(loc='upper left', fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/volatility/VIX_Realized_Vol_Time_Series_(Monthly).png', bbox_inches='tight')
plt.show()  

# Difference between VIX and realized volatility
data_monthly['VIX_RV_Difference'] = data_monthly['VIX'] - data_monthly['RV_next_month']
plt.figure(figsize=(14, 7))
plt.plot(data_monthly.index, data_monthly['VIX_RV_Difference'], color='#122599', lw=2)
plt.title(f'Difference between VIX and Realized Volatility (Monthly)', fontsize=16)
plt.ylabel('VIX - RV (%)', fontsize=16)
plt.xlabel('Date', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/volatility/VIX_Realized_Vol_Difference_(Monthly).png', bbox_inches='tight')
plt.show()

# Calculate the average difference between VIX and realized volatility
mean_diff = np.round(data_monthly['VIX_RV_Difference'].mean(), 2)
std_diff = np.round(data_monthly['VIX_RV_Difference'].std(), 2)
print(f'VIX - RV mean: {mean_diff}')
print(f'VIX - RV standard deviation: {std_diff}')
# Calculate the proportion of times the VIX exceeds realized volatility
percent_vix_larger = np.sum(data_monthly['VIX_RV_Difference'] > 0) / len(data_monthly) * 100
percent_rv_larger = 100 - percent_vix_larger
print(f'VIX > RV: {percent_vix_larger:.2f}%')
print(f'VIX < RV: {percent_rv_larger:.2f}%')

# VIX and realized volatility difference vs VIX
plt.figure(figsize=(14, 7))
plt.plot(data_monthly['VIX'], data_monthly['VIX_RV_Difference'], 'o', markersize=5, color='black')
plt.axhline(y=mean_diff, color='red', linestyle='--', linewidth=1.5, label='Mean VIX - RV')
plt.title(f'VIX - RV vs VIX (Monthly', fontsize=16)
plt.ylabel('VIX - RV (%)', fontsize=16)
plt.xlabel('VIX', fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.grid(True)
plt.tight_layout()
plt.savefig('plots/volatility/VIX_RV_Difference_vs_VIX_(Monthly).png', bbox_inches='tight')
plt.show()
