#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stock Data Helper Functions
"""

import pandas as pd
import numpy as np
from datetime import date, timedelta, datetime

#===========================================================================================
# Function to build the option ticker
#===========================================================================================
def get_stock_data(client, stock_ticker, start_date, end_date):
    """
    Pulls historical stock data for a given ticker and date range.
    """
    try:
        # Pull the adjusted stock data
        aggs = client.get_aggs(stock_ticker, 1, "day", start_date, end_date, adjusted=True)
        stock_df = pd.DataFrame(aggs)
        # Format the date
        stock_df['date'] = pd.to_datetime(stock_df['timestamp'], unit='ms').dt.date
        stock_df = stock_df.set_index('date').sort_index()
        stock_df = stock_df[['close']]
        
        # Pull the unadjusted stock data
        aggs = client.get_aggs(stock_ticker, 1, "day", start_date, end_date, adjusted=False)
        unadj_stock_df = pd.DataFrame(aggs)
        # Format the date
        unadj_stock_df['date'] = pd.to_datetime(unadj_stock_df['timestamp'], unit='ms').dt.date
        unadj_stock_df = unadj_stock_df.set_index('date').sort_index()
        unadj_stock_df = unadj_stock_df[['close']].rename(columns={'close': 'unadjusted_close'})
        
        # Merge the adjusted and unadjusted data
        stock_df = stock_df.join(unadj_stock_df, how='left')
        
        if stock_df['unadjusted_close'].isnull().all():
            stock_df = stock_df.drop('unadjusted_close', axis=1) 
        
        return stock_df
    except Exception as e:
        print(f"Error fetching stock data: {e}")
        return pd.DataFrame()

#===========================================================================================
# Function to get the current stock price
#=========================================================================================== 
def get_current_stock_price(client, stock_ticker):
    """
    Fetches the last traded price for a stock.
    Falls back to the last close if snapshot is unavailable.
    """
    try:
        snapshot = client.get_snapshot_ticker(ticker=stock_ticker, market_type='stocks')
        if snapshot.ticker.last_trade.price:
            return snapshot.ticker.last_trade.price
        elif snapshot.ticker.day.close:
            return snapshot.ticker.day.close
    except Exception as e:
        print(f"Error getting snapshot, falling back to last close: {e}")
        
    # Fallback method
    try:
        today = date.today().isoformat()
        aggs = client.get_aggs(stock_ticker, 1, "day", today, today)
        if aggs:
            return aggs[0].close
    except Exception as e2:
        print(f"Could not get any price for {stock_ticker}: {e2}")
        return None

#===========================================================================================
# Function to get the most recent end of day stock price
#=========================================================================================== 
def get_EOD_stock_price(client, stock_ticker):
    """
    Gets the most recent End-of-Day closing price for a stock
    by fetching the last 5 days and taking the most recent.
    """
    try:
        # Get last 5 trading days to ensure we get data
        start_date = (date.today() - timedelta(days=5)).isoformat()
        end_date = date.today().isoformat()
        aggs = client.get_aggs(stock_ticker, 1, "day", start_date, end_date)
        if not aggs:
            print(f"No EOD price data found for {stock_ticker}")
            return None, None

        # Get the most recent EOD price
        last_agg = aggs[-1]
        last_price = last_agg.close
        last_date = pd.to_datetime(last_agg.timestamp, unit='ms').date()
        
        print(f"Using {stock_ticker} EOD price from {last_date}: ${last_price}")
        return last_price, last_date

    except Exception as e:
        print(f"Error fetching EOD price: {e}")
        return None, None