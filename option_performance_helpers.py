#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions to help generate performance metrics for option strategies
"""

import pandas as pd
import numpy as np

#===========================================================================================
# Function to generate performance metrics
#===========================================================================================
def generate_performance_metrics(results):
    """
    Calculates the mean return, standard deviation of returns, and Sharpe Ratio from a given strategy
    """
    
    # Generate the performance metrics
    return_mean = np.round(results['Return'].mean() * 100, 2)
    return_std = np.round(results['Return'].std() * 100, 2)
    sharpe_ratio = np.round(return_mean / return_std, 2)
    
    return return_mean, return_std, sharpe_ratio

#===========================================================================================
# Function to get the performance metrics for an equally weighted strategy
#===========================================================================================
def calculate_equal_weight_performance(data, option_type, start_date, end_date, rf, N=52):
    """
    Generates equally weighted portfolio returns for a dataframe of trades.
    Returns for weeks where no trades are placed are filled with 0 (holding cash).
    """
    backtest_period = pd.date_range(start=start_date, end=end_date, freq='W-WED')

    # Filter for the specific option type
    data = data[data['Option Type'] == option_type]
    if data.empty:
        print(f"No trades found for {option_type}")
        return
    
    # Group by date to get weekly portfolio returns
    portfolio_returns = data.groupby('Entry Date')['Return'].mean()

    # Fill weeks with no trades with 0 (holding cash)
    portfolio_returns.index = pd.to_datetime(portfolio_returns.index, utc=True).tz_convert(None)
    portfolio_returns = portfolio_returns.reindex(backtest_period, fill_value=0)

    # Calculate annualized stats
    annualized_return = np.round(100 * portfolio_returns.mean() * N, 2)
    annualized_std = np.round(100 * portfolio_returns.std() * np.sqrt(N), 2)
    sharpe_ratio = np.round((annualized_return - 100 * rf) / annualized_std, 2)
    
    return annualized_return, annualized_std, sharpe_ratio

#===========================================================================================
# Function to get the performance metrics for an equally weighted strategy by industry
#===========================================================================================
def calculate_equal_weight_industry_performance(data, option_type, start_date, end_date, rf, N=52):
    """
    Generates equally weighted portfolio returns by industry for a dataframe of trades.
    Returns for weeks where no trades are placed are filled with 0 (holding cash).
    """
    backtest_period = pd.date_range(start=start_date, end=end_date, freq='W-WED')

    # Filter for the specific option type
    data = data[data['Option Type'] == option_type]
    if data.empty:
        print(f"No trades found for {option_type}")
        return
    
    # Group by date and industry to get weekly portfolio returns
    portfolio_returns = data.groupby(['Entry Date', 'Industry'])['Return'].mean()

    # Fill weeks with no trades with 0 (holding cash) by pivoting to a Date x Industry matrix
    portfolio_returns = portfolio_returns.unstack(level='Industry', fill_value=0)
    portfolio_returns.index = pd.to_datetime(portfolio_returns.index, utc=True).tz_convert(None)
    portfolio_returns = portfolio_returns.reindex(backtest_period, fill_value=0)
    
    # Calculate annualized stats
    annualized_return = portfolio_returns.mean() * N
    annualized_std = portfolio_returns.std() * np.sqrt(N)
    sharpe_ratio = (annualized_return - rf) / annualized_std
    
    # Consolidate the performance metrics into a dataframe
    industry_stats = pd.DataFrame({
        'Option Type': option_type,
        'Annualized Return (%)': np.round(100 * annualized_return, 2),
        'Annualized STD (%)': np.round(100 * annualized_std, 2),
        'Sharpe Ratio': np.round(sharpe_ratio, 2),
        'Active Weeks (%)': np.round((portfolio_returns != 0).mean() * 100, 1)
    }).sort_values('Sharpe Ratio', ascending=False)
    industry_stats.index.name = 'Industry'
    industry_stats = industry_stats.reset_index()
    
    return industry_stats

#===========================================================================================
# Function to get the performance metrics for a z-score weighted strategy
#===========================================================================================
def calculate_zscore_weight_performance(data, option_type, weight_col, start_date, end_date, rf, N=52):
    """
    Generates z-score weighted portfolio returns for a dataframe of trades.
    Returns for weeks where no trades are placed are filled with 0 (holding cash).
    """
    backtest_period = pd.date_range(start=start_date, end=end_date, freq='W-WED')

    # Filter for the specific option type
    data = data[data['Option Type'] == option_type]
    if data.empty:
        print(f"No trades found for {option_type}")
        return
    
    # Group by date to get weekly portfolio returns
    def weighted_mean(group):
        weights = group[weight_col] / group[weight_col].sum()
        return pd.Series({'Return': np.average(group['Return'], weights=weights)})
    portfolio_returns = data.groupby(['Entry Date']).apply(weighted_mean, include_groups=False)

    # Fill weeks with no trades with 0 (holding cash)
    portfolio_returns.index = pd.to_datetime(portfolio_returns.index, utc=True).tz_convert(None)
    portfolio_returns = portfolio_returns.reindex(backtest_period, fill_value=0)

    # Calculate annualized stats
    annualized_return = np.round(100 * portfolio_returns.mean() * N, 2)
    annualized_std = np.round(100 * portfolio_returns.std() * np.sqrt(N), 2)
    sharpe_ratio = np.round((annualized_return - 100 * rf) / annualized_std, 2)
    
    return annualized_return, annualized_std, sharpe_ratio