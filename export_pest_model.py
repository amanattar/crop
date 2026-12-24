"""Convert the CNN saved by cnn_model.ipynb into the file the app loads.

Run this only after retraining the CNN:
    pip install -r requirements-train.txt
    python export_pest_model.py
"""
import h5py
import numpy as np

SOURCE = 'Trained_model.h5'
TARGET = 'Trained_model.npz'
LAYERS = ('conv1', 'conv2', 'conv3', 'dense1', 'dense2')


def read_layers(path):
    """Return the (kernel, bias) pairs in network order."""
    pairs = []
    with h5py.File(path, 'r') as saved:
        weights = saved['model_weights']
        for layer in weights.attrs['layer_names']:
            group = weights[layer]
            names = group.attrs['weight_names']
            if len(names):
                kernel, bias = (group[name][()] for name in names)
                pairs.append((kernel, bias))
    return pairs


if __name__ == '__main__':
    pairs = read_layers(SOURCE)
    if len(pairs) != len(LAYERS):
        raise SystemExit('Expected %d layers with weights, found %d'
                         % (len(LAYERS), len(pairs)))
    arrays = {}
    for name, (kernel, bias) in zip(LAYERS, pairs):
        arrays[name + '_kernel'], arrays[name + '_bias'] = kernel, bias
    np.savez(TARGET, **arrays)
    print('Saved', TARGET)
