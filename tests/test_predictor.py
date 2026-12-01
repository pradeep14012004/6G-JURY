import numpy as np
import pytest
from sklearn.preprocessing import MinMaxScaler

from modules.preprocessing import FEATURE_COLS
from modules.predictor import predict_next


class FixedPredictionModel:
    def __init__(self, prediction):
        self.prediction = prediction
        self.input = None

    def predict(self, values, verbose=0):
        self.input = values
        return np.array([[self.prediction]])


def test_predict_next_scales_raw_window_and_returns_mbps():
    training_values = np.zeros((2, len(FEATURE_COLS)))
    training_values[:, 0] = [0.0, 100.0]
    scaler = MinMaxScaler().fit(training_values)
    model = FixedPredictionModel(0.4)

    prediction = predict_next(model, np.array([25.0, 50.0]), scaler)

    assert prediction == pytest.approx(40.0)
    assert model.input.shape == (1, 20, 1)
    assert np.allclose(model.input[0, :, 0], [0.25] * 19 + [0.5])


def test_predict_next_rejects_empty_window():
    training_values = np.zeros((2, len(FEATURE_COLS)))
    scaler = MinMaxScaler().fit(training_values)

    with pytest.raises(ValueError, match="at least one observation"):
        predict_next(FixedPredictionModel(0.0), np.array([]), scaler)
