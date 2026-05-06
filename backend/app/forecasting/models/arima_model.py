import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.statespace.sarimax import SARIMAX
import pandas as pd
import joblib


class ARIMAModel:

    def __init__(
        self,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7)
    ):

        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
        self.fitted_model = None

    def train(self, train_df, target_col="sales"):

        series = train_df[target_col]

        self.model = SARIMAX(
            series,
            order=self.order,
            seasonal_order=self.seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        self.fitted_model = self.model.fit(disp=False)

        return self.fitted_model

    def predict(self, steps=56):

        forecast = self.fitted_model.forecast(steps=steps)

        return forecast.tolist()

    def save_model(self, path):

        joblib.dump(self.fitted_model, path)

    def load_model(self, path):

        self.fitted_model = joblib.load(path)

        return self.fitted_model