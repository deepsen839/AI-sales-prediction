import pandas as pd
import numpy as np


def load_data(file_path):

    # =========================
    # Load CSV or Excel
    # =========================

    if str(file_path).endswith(".csv"):

        df = pd.read_csv(file_path)

    else:

        df = pd.read_excel(file_path)

    print("\nDataset Loaded Successfully")

    print("\nColumns Found:")

    print(df.columns.tolist())

    return df


def standardize_columns(df):

    # =========================
    # Standardize Column Names
    # =========================

    df.columns = [
        col.strip().lower().replace(" ", "_")
        for col in df.columns
    ]

    return df


def detect_columns(df):

    columns = df.columns.tolist()

    print("\nDetected Standardized Columns:")

    print(columns)

    date_col = None
    state_col = None
    sales_col = None

    # =========================
    # Detect Date Column
    # =========================

    for col in columns:

        if any(keyword in col for keyword in [
            "date",
            "order_date",
            "invoice_date",
            "timestamp"
        ]):

            date_col = col

            break

    # =========================
    # Detect State Column
    # =========================

    for col in columns:

        if any(keyword in col for keyword in [
            "state",
            "province",
            "region",
            "location"
        ]):

            state_col = col

            break

    # =========================
    # Detect Sales Column
    # =========================

    for col in columns:

        if any(keyword in col for keyword in [
            "sales",
            "weekly_sales",
            "revenue",
            "amount",
            "total_sales",
            "total",
            "value",
            "target",
            "qty",
            "quantity"
        ]):

            sales_col = col

            break

    # =========================
    # Validation
    # =========================

    if not date_col:

        raise Exception(
            f"Date column not found. Available columns: {columns}"
        )

    if not state_col:

        raise Exception(
            f"State column not found. Available columns: {columns}"
        )

    if not sales_col:

        raise Exception(
            f"Sales column not found. Available columns: {columns}"
        )

    print(f"\nDate Column: {date_col}")

    print(f"State Column: {state_col}")

    print(f"Sales Column: {sales_col}")

    return date_col, state_col, sales_col


def convert_date_column(df, date_col):

    # =========================
    # Convert to datetime
    # =========================

    df[date_col] = pd.to_datetime(
        df[date_col]
    )

    return df


def sort_dataset(
    df,
    state_col,
    date_col
):

    # =========================
    # Sort by state + date
    # =========================

    df = df.sort_values(
        [state_col, date_col]
    )

    return df


def fill_missing_dates(
    df,
    state_col,
    date_col,
    target_col
):

    # =========================
    # Fill missing dates
    # =========================

    final_data = []

    states = df[state_col].unique()

    for state in states:

        temp = df[
            df[state_col] == state
        ].copy()

        temp = temp.sort_values(
            date_col
        )

        full_dates = pd.date_range(
            start=temp[date_col].min(),
            end=temp[date_col].max(),
            freq="D"
        )

        temp = (
            temp.set_index(date_col)
            .reindex(full_dates)
            .rename_axis(date_col)
            .reset_index()
        )

        temp[state_col] = state

        final_data.append(temp)

    final_df = pd.concat(
        final_data,
        ignore_index=True
    )

    return final_df


def fill_missing_values(
    df,
    target_col
):

    # =========================
    # Fill missing sales values
    # =========================

    df[target_col] = (
        df[target_col]
        .interpolate(method="linear")
    )

    df[target_col] = (
        df[target_col]
        .ffill()
    )

    df[target_col] = (
        df[target_col]
        .bfill()
    )

    return df


def rename_columns(
    df,
    date_col,
    state_col,
    sales_col
):

    # =========================
    # Rename to standard names
    # =========================

    df = df.rename(
        columns={
            date_col: "date",
            state_col: "state",
            sales_col: "sales"
        }
    )

    return df


def remove_duplicates(df):

    # =========================
    # Remove duplicate rows
    # =========================

    df = df.drop_duplicates()

    return df


def preprocess_pipeline(file_path):

    # =========================
    # Load Data
    # =========================

    df = load_data(file_path)

    # =========================
    # Standardize Columns
    # =========================

    df = standardize_columns(df)

    # =========================
    # Detect Important Columns
    # =========================

    date_col, state_col, sales_col = detect_columns(df)

    # =========================
    # Convert Date Column
    # =========================

    df = convert_date_column(
        df,
        date_col
    )

    # =========================
    # Sort Dataset
    # =========================

    df = sort_dataset(
        df,
        state_col,
        date_col
    )

    # =========================
    # Fill Missing Dates
    # =========================

    df = fill_missing_dates(
        df,
        state_col,
        date_col,
        sales_col
    )

    # =========================
    # Fill Missing Values
    # =========================

    df = fill_missing_values(
        df,
        sales_col
    )

    # =========================
    # Rename Columns
    # =========================

    df = rename_columns(
        df,
        date_col,
        state_col,
        sales_col
    )

    # =========================
    # Remove Duplicates
    # =========================

    df = remove_duplicates(df)

    # =========================
    # Final Sorting
    # =========================

    df = df.sort_values(
        ["state", "date"]
    )

    df.reset_index(
        drop=True,
        inplace=True
    )

    print("\nPreprocessing Completed Successfully")

    print("\nSample Data:")

    print(df.head())

    return df