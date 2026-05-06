from prophet import Prophet
import pandas as pd
import joblib


class ProphetForecastModel:

    def __init__(self):

        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False
        )

    def prepare_data(
        self,
        df,
        date_col="date",
        target_col="sales"
    ):
        """
        Prophet requires columns:
        ds -> date
        y  -> target
        """

        prophet_df = df[[date_col, target_col]].copy()

        prophet_df.columns = ["ds", "y"]

        return prophet_df

    def train(
        self,
        train_df,
        date_col="date",
        target_col="sales"
    ):

        prophet_df = self.prepare_data(
            train_df,
            date_col,
            target_col
        )

        self.model.fit(prophet_df)

        return self.model

    def predict(self, periods=56):

        future = self.model.make_future_dataframe(
            periods=periods
        )

        forecast = self.model.predict(future)

        preds = forecast.tail(periods)["yhat"].tolist()

        return preds

    def save_model(self, path):

        joblib.dump(self.model, path)

    def load_model(self, path):

        self.model = joblib.load(path)

        return self.model