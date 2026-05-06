import joblib
import numpy as np

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense,
    LSTM,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping


class LSTMForecastModel:

    def __init__(self):

        self.scaler = MinMaxScaler()

        self.model = None

        self.lookback = 30

    def create_sequences(self, data):

        X = []
        y = []

        for i in range(self.lookback, len(data)):

            X.append(data[i-self.lookback:i])

            y.append(data[i])

        return np.array(X), np.array(y)

    def build_model(self):

        model = Sequential()

        model.add(
            LSTM(
                64,
                activation="relu",
                return_sequences=True,
                input_shape=(self.lookback, 1)
            )
        )

        model.add(Dropout(0.2))

        model.add(
            LSTM(
                32,
                activation="relu"
            )
        )

        model.add(Dropout(0.2))

        model.add(Dense(1))

        model.compile(
            optimizer="adam",
            loss="mse"
        )

        return model

    def train(
        self,
        train_df,
        target_col="sales",
        epochs=10,
        batch_size=32
    ):

        values = train_df[target_col].values.reshape(-1, 1)

        scaled = self.scaler.fit_transform(values)

        X_train, y_train = self.create_sequences(scaled)

        X_train = X_train.reshape(
            (X_train.shape[0], X_train.shape[1], 1)
        )

        self.model = self.build_model()

        early_stop = EarlyStopping(
            monitor="loss",
            patience=5,
            restore_best_weights=True
        )

        self.model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=1,
            callbacks=[early_stop]
        )

        return self.model

    def predict(
        self,
        train_df,
        target_col="sales",
        future_steps=56
    ):

        history = train_df[target_col].values.reshape(-1, 1)

        scaled_history = self.scaler.transform(history)

        input_seq = scaled_history[-self.lookback:]

        predictions = []

        for _ in range(future_steps):

            X_input = input_seq.reshape(
                (1, self.lookback, 1)
            )

            pred = self.model.predict(
                X_input,
                verbose=0
            )

            predictions.append(pred[0][0])

            input_seq = np.append(
                input_seq[1:],
                pred,
                axis=0
            )

        predictions = np.array(predictions).reshape(-1, 1)

        predictions = self.scaler.inverse_transform(
            predictions
        )

        return predictions.flatten().tolist()

    def save_model(self, model_path, scaler_path):

        self.model.save(model_path)

        joblib.dump(self.scaler, scaler_path)

    def load_scaler(self, scaler_path):

        self.scaler = joblib.load(scaler_path)

        return self.scaler