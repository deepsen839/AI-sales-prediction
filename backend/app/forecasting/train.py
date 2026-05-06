import os
import json
import pandas as pd

from sklearn.model_selection import train_test_split

from app.config import (
    DATA_PATH,
    MODEL_DIR
)

from app.forecasting.preprocess import (
    preprocess_pipeline
)

from app.forecasting.feature_engineering import (
    feature_engineering_pipeline
)

from app.forecasting.evaluate import (
    evaluate_model,
    select_best_model
)

from app.forecasting.models.arima_model import (
    ARIMAModel
)

from app.forecasting.models.prophet_model import (
    ProphetForecastModel
)

from app.forecasting.models.xgboost_model import (
    XGBoostForecastModel
)

from app.forecasting.models.lstm_model import (
    LSTMForecastModel
)


def time_series_split(df, test_size=56):

    train_df = df.iloc[:-test_size]

    valid_df = df.iloc[-test_size:]

    return train_df, valid_df


def train_state_models(state_df, state):

    results = {}

    train_df, valid_df = time_series_split(state_df)

    y_true = valid_df["sales"].values

    # =========================
    # ARIMA
    # =========================

    print(f"Training ARIMA for {state}")

    arima_model = ARIMAModel()

    arima_model.train(train_df)

    arima_preds = arima_model.predict(
        steps=len(valid_df)
    )

    arima_metrics = evaluate_model(
        y_true,
        arima_preds
    )

    results["ARIMA"] = arima_metrics

    arima_model.save_model(
        MODEL_DIR / f"{state}_arima.pkl"
    )

    # =========================
    # Prophet
    # =========================

    print(f"Training Prophet for {state}")

    prophet_model = ProphetForecastModel()

    prophet_model.train(train_df)

    prophet_preds = prophet_model.predict(
        periods=len(valid_df)
    )

    prophet_metrics = evaluate_model(
        y_true,
        prophet_preds
    )

    results["PROPHET"] = prophet_metrics

    prophet_model.save_model(
        MODEL_DIR / f"{state}_prophet.pkl"
    )

    # =========================
    # XGBoost
    # =========================

    print(f"Training XGBoost for {state}")

    xgb_model = XGBoostForecastModel()

    xgb_model.train(train_df)

    xgb_preds = xgb_model.predict(valid_df)

    xgb_metrics = evaluate_model(
        y_true,
        xgb_preds
    )

    results["XGBOOST"] = xgb_metrics

    xgb_model.save_model(
        MODEL_DIR / f"{state}_xgboost.pkl"
    )

    # =========================
    # LSTM
    # =========================

    print(f"Training LSTM for {state}")

    lstm_model = LSTMForecastModel()

    lstm_model.train(train_df)

    lstm_preds = lstm_model.predict(
        train_df=train_df,
        future_steps=len(valid_df)
    )

    lstm_metrics = evaluate_model(
        y_true,
        lstm_preds
    )

    results["LSTM"] = lstm_metrics

    lstm_model.save_model(
        MODEL_DIR / f"{state}_lstm.keras",
        MODEL_DIR / f"{state}_scaler.pkl"
    )

    # =========================
    # Best Model Selection
    # =========================

    best_model = select_best_model(results)

    metadata = {
        "state": state,
        "best_model": best_model,
        "metrics": results
    }

    with open(
        MODEL_DIR / f"{state}_metadata.json",
        "w"
    ) as f:

        json.dump(metadata, f, indent=4)

    print(f"Best Model for {state}: {best_model}")

    return metadata


def train_all_states():

    df = preprocess_pipeline(DATA_PATH)

    df = feature_engineering_pipeline(df)

    states = df["state"].unique()

    all_results = []

    for state in states:

        print("=" * 50)

        print(f"Processing State: {state}")

        state_df = df[
            df["state"] == state
        ].copy()

        state_df = state_df.sort_values(
            "date"
        )

        metadata = train_state_models(
            state_df,
            state
        )

        all_results.append(metadata)

    return all_results


if __name__ == "__main__":

    train_all_states()