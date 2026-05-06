import json
import pandas as pd

from tensorflow.keras.models import load_model

from app.config import (
    MODEL_DIR,
    DATA_PATH
)

from app.forecasting.preprocess import (
    preprocess_pipeline
)

from app.forecasting.feature_engineering import (
    feature_engineering_pipeline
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


def load_best_model_metadata(state):

    metadata_path = (
        MODEL_DIR /
        f"{state}_metadata.json"
    )

    with open(metadata_path, "r") as f:

        metadata = json.load(f)

    return metadata


def predict_sales(
    state,
    weeks=8
):

    metadata = load_best_model_metadata(state)

    best_model = metadata["best_model"]

    future_days = weeks * 7

    df = preprocess_pipeline(DATA_PATH)

    df = feature_engineering_pipeline(df)

    state_df = df[
        df["state"] == state
    ].copy()

    state_df = state_df.sort_values(
        "date"
    )

    # ==========================
    # ARIMA
    # ==========================

    if best_model == "ARIMA":

        model = ARIMAModel()

        model.load_model(
            MODEL_DIR / f"{state}_arima.pkl"
        )

        preds = model.predict(
            steps=future_days
        )

    # ==========================
    # PROPHET
    # ==========================

    elif best_model == "PROPHET":

        model = ProphetForecastModel()

        model.load_model(
            MODEL_DIR / f"{state}_prophet.pkl"
        )

        preds = model.predict(
            periods=future_days
        )

    # ==========================
    # XGBOOST
    # ==========================

    elif best_model == "XGBOOST":

        model = XGBoostForecastModel()

        model.load_model(
            MODEL_DIR / f"{state}_xgboost.pkl"
        )

        future_df = state_df.tail(future_days)

        preds = model.predict(future_df)

    # ==========================
    # LSTM
    # ==========================

    elif best_model == "LSTM":

        model = LSTMForecastModel()

        model.model = load_model(
            MODEL_DIR / f"{state}_lstm.keras"
        )

        model.load_scaler(
            MODEL_DIR / f"{state}_scaler.pkl"
        )

        preds = model.predict(
            train_df=state_df,
            future_steps=future_days
        )

    else:

        raise Exception("Invalid model")

    return {
        "state": state,
        "model_used": best_model,
        "forecast": preds
    }