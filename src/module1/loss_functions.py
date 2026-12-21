import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def calculate_metrics(y_true, y_pred, huber_delta=100000.0):
    """
    Calculate the five evaluation metrics.
    Huber delta is fixed at 100000 tonnes.
    """

    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    errors = np.asarray(y_true) - np.asarray(y_pred)
    abs_errors = np.abs(errors)

    huber_loss = np.where(
        abs_errors <= huber_delta,
        0.5 * errors ** 2,
        huber_delta * (abs_errors - 0.5 * huber_delta)
    ).mean()

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Huber_Loss": huber_loss
    }
