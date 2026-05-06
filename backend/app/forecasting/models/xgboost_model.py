import joblib
import pandas as pd

from xgboost import XGBRegressor


class XGBoostForecastModel:

    def __init__(self):

        self.model = XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42
        )

        self.feature_columns = None

    def prepare_features(
        self,
        df,
        target_col="sales"
    ):

        # =========================
        # Drop non-feature columns
        # =========================

        exclude_cols = [
            "date",
            "state",
            target_col
        ]

        feature_df = df.drop(
            columns=exclude_cols,
            errors="ignore"
        )

        # =========================
        # Convert categorical columns
        # =========================

        categorical_cols = feature_df.select_dtypes(
            include=["object"]
        ).columns

        feature_df = pd.get_dummies(
            feature_df,
            columns=categorical_cols,
            drop_first=True
        )

        self.feature_columns = feature_df.columns.tolist()

        X = feature_df

        y = df[target_col]

        return X, y

    def train(
        self,
        train_df,
        target_col="sales"
    ):

        X_train, y_train = self.prepare_features(
            train_df,
            target_col
        )

        self.model.fit(
            X_train,
            y_train
        )

        return self.model

    def predict(
        self,
        future_df
    ):

        exclude_cols = [
            "date",
            "state",
            "sales"
        ]

        X_future = future_df.drop(
            columns=exclude_cols,
            errors="ignore"
        )

        # =========================
        # Encode categorical columns
        # =========================

        categorical_cols = X_future.select_dtypes(
            include=["object"]
        ).columns

        X_future = pd.get_dummies(
            X_future,
            columns=categorical_cols,
            drop_first=True
        )

        # =========================
        # Align columns
        # =========================

        for col in self.feature_columns:

            if col not in X_future.columns:

                X_future[col] = 0

        X_future = X_future[
            self.feature_columns
        ]

        preds = self.model.predict(
            X_future
        )

        return preds.tolist()

    def save_model(self, path):

        joblib.dump(
            {
                "model": self.model,
                "features": self.feature_columns
            },
            path
        )

    def load_model(self, path):

        data = joblib.load(path)

        self.model = data["model"]

        self.feature_columns = data["features"]

        return self.model