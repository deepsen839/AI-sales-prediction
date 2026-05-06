import pandas as pd
import numpy as np


def create_lag_features(
    df,
    target_col="sales",
    lags=[1, 7, 30]
):
    """
    Create lag features
    """

    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)

    return df


def create_rolling_features(
    df,
    target_col="sales",
    windows=[7, 14, 30]
):
    """
    Create rolling mean and std features
    """

    for window in windows:

        df[f"rolling_mean_{window}"] = (
            df[target_col]
            .rolling(window=window)
            .mean()
        )

        df[f"rolling_std_{window}"] = (
            df[target_col]
            .rolling(window=window)
            .std()
        )

    return df


def create_date_features(df, date_col="date"):
    """
    Create calendar features
    """

    df["day_of_week"] = df[date_col].dt.dayofweek

    df["day"] = df[date_col].dt.day

    df["month"] = df[date_col].dt.month

    df["quarter"] = df[date_col].dt.quarter

    df["year"] = df[date_col].dt.year

    df["week_of_year"] = df[date_col].dt.isocalendar().week.astype(int)

    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    return df


def create_holiday_feature(df, date_col="date"):
    """
    Simple holiday flag
    """

    holiday_months = [1, 10, 11, 12]

    df["holiday_flag"] = (
        df[date_col].dt.month.isin(holiday_months)
    ).astype(int)

    return df


def remove_na_rows(df):
    """
    Remove rows with NaN generated from lag features
    """

    df = df.dropna()

    return df


def feature_engineering_pipeline(df):

    df = create_lag_features(df)

    df = create_rolling_features(df)

    df = create_date_features(df)

    df = create_holiday_feature(df)

    df = remove_na_rows(df)

    return df