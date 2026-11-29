import pandas as pd
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(".."))
from src.cleaning import clean_stocks,align_calendar
from src.build_dataset import build_dataset


def test_fill_missing_rate():
    """A session day without an NBP rate gets the rate from the previous day."""
    dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03"]), name="date")
    prices = pd.DataFrame({"Bank": [100.0, 101.0]}, index=dates)

    fx_dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02"]), name="date")
    fx_rates = pd.DataFrame({"EUR": [4.30]}, index=fx_dates)

    result = align_calendar(prices, fx_rates)

    assert len(result) == 2
    assert result.loc[pd.Timestamp("2024-01-03"), "EUR"] == 4.30


def test_limit_missing_rate():
    """ A rate older than max_fill_days is not used and the session day is dropped """
    
    dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02","2024-01-08"]), name = "date")
    prices = pd.DataFrame({"Bank": [100.0, 101.0]}, index=dates)

    fx_dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02"]), name="date")
    fx_rates = pd.DataFrame({"EUR": [4.30]}, index=fx_dates)
    result = align_calendar(prices, fx_rates)

    assert len(result) == 1
    assert list(result.index) == [pd.Timestamp("2024-01-02")]


def test_no_session_days():
    """FX quotes from days without a stock session do not appear in the result."""
    dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-04"]), name="date")
    prices = pd.DataFrame({"Bank": [100.0, 102.0]}, index=dates)

    fx_dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]), name="date")
    fx_rates = pd.DataFrame({"EUR": [4.30, 4.31, 4.32]}, index=fx_dates)

    result = align_calendar(prices, fx_rates)

    assert list(result.index) == [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04")]


def test_no_curr_days():
    """An NBP rate from a day without a stock session fills the next session day."""
    
    dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02", "2024-01-05"]), name="date")
    prices = pd.DataFrame({"Bank": [100.0, 102.0]}, index=dates)

    fx_dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-04"]), name="date")
    fx_rates = pd.DataFrame({"EUR": [4.32]}, index=fx_dates)

    result = align_calendar(prices, fx_rates)

    assert list(result.index) == [pd.Timestamp("2024-01-05")]
    assert result.loc["2024-01-05"]["EUR"] == 4.32


def test_columns():
    """ """
    dates = pd.DatetimeIndex(pd.to_datetime(["2024-01-02"]), name="date")
    prices = pd.DataFrame({"Bank_1": [100.0], "Bank_2": [101.0]}, index=dates)
    
    fx_rates = pd.DataFrame({"Curr_1": [4.32], "Curr_2": [0.34], "Curr_3": [1.53]}, index=dates)
    
    result = align_calendar(prices, fx_rates)
    assert len(list(result.columns)) == 5
    assert list(result.columns) == ["Bank_1","Bank_2","Curr_1","Curr_2","Curr_3"]
