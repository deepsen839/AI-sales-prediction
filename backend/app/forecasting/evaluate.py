import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)


def calculate_mae(y_true, y_pred):

    return mean_absolute_error(
        y_true,
        y_pred
    )


def calculate_rmse(y_true, y_pred):

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    return rmse


def calculate_mape(y_true, y_pred):

    y_true = np.array(y_true)

    y_pred = np.array(y_pred)

    mape = np.mean(
        np.abs(
            (y_true - y_pred) / y_true
        )
    ) * 100

    return mape


def evaluate_model(
    y_true,
    y_pred
):

    metrics = {
        "MAE": calculate_mae(
            y_true,
            y_pred
        ),

        "RMSE": calculate_rmse(
            y_true,
            y_pred
        ),

        "MAPE": calculate_mape(
            y_true,
            y_pred
        )
    }

    return metrics


def select_best_model(results_dict):
    """
    Select best model using lowest RMSE
    """

    best_model = min(
        results_dict,
        key=lambda x: results_dict[x]["RMSE"]
    )

    return best_model