"""Runs the pest photo CNN with NumPy, so the app does not need TensorFlow.

The network is the one built in cnn_model.ipynb: three rounds of 3x3
convolution + ReLU + 2x2 max pooling, then two dense layers. Its weights are
in Trained_model.npz, which export_pest_model.py makes from Trained_model.h5.
"""
import numpy as np
from PIL import Image

IMAGE_SIZE = (64, 64)
CONV_LAYERS = ('conv1', 'conv2', 'conv3')


def load_image(path):
    """Read a photo as a 64x64 RGB array, scaled to 0-1 as in training."""
    with Image.open(path) as photo:
        photo = photo.convert('RGB').resize(IMAGE_SIZE, Image.Resampling.NEAREST)
        return np.asarray(photo, dtype=np.float32) / 255.0


def _relu(x):
    return np.maximum(x, 0)


def _convolve(x, kernel, bias):
    windows = np.lib.stride_tricks.sliding_window_view(
        x, kernel.shape[:2], axis=(0, 1))  # rows, cols, channels, 3, 3
    return np.tensordot(windows, kernel, axes=([3, 4, 2], [0, 1, 2])) + bias


def _max_pool(x):
    rows, cols = x.shape[0] // 2, x.shape[1] // 2
    x = x[:rows * 2, :cols * 2]
    return x.reshape(rows, 2, cols, 2, -1).max(axis=(1, 3))


class PestModel:
    def __init__(self, weights_path):
        with np.load(weights_path) as weights:
            self.weights = dict(weights)

    def _layer(self, name):
        return self.weights[name + '_kernel'], self.weights[name + '_bias']

    def predict_proba(self, photo):
        """Probability of each of the 10 pests for one loaded photo."""
        x = photo
        for name in CONV_LAYERS:
            x = _max_pool(_relu(_convolve(x, *self._layer(name))))
        kernel, bias = self._layer('dense1')
        x = _relu(x.reshape(-1) @ kernel + bias)
        kernel, bias = self._layer('dense2')
        x = x @ kernel + bias
        x = np.exp(x - x.max())
        return x / x.sum()

    def predict(self, photo):
        """Class number of the most likely pest for one loaded photo."""
        return int(self.predict_proba(photo).argmax())
