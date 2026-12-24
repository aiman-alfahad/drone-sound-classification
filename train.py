"""Reproduce the model from local bruit_data and drone_data directories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from classify import LAGS, features


def dataset(root):
    records = {}
    for label, folder in enumerate(('bruit_data', 'drone_data')):
        paths = sorted((root / folder).glob('*.wav'))
        if not paths:
            raise ValueError(f'No WAV files in {folder}')
        for path in paths:
            key = hashlib.sha256(path.read_bytes()).hexdigest()
            if key in records and records[key][0] != label:
                records[key] = (-1, path)
            else:
                records[key] = (label, path)
    groups = [[], []]
    for key, (label, path) in records.items():
        if label >= 0:
            groups[int(key[:8], 16) % 5 == 0].append((features(path), label))
    return groups


def fit(rows):
    x = np.array([[1.0, *values] for values, _ in rows])
    y = np.array([label for _, label in rows])
    w = np.zeros(x.shape[1])
    for _ in range(1000):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -60, 60)))
        gradient = x.T @ (y - p) / len(y)
        gradient[1:] -= 0.001 * w[1:]
        w += 0.4 * gradient
    return w


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, default=Path('trained.json'))
    args = parser.parse_args()
    try:
        train, test = dataset(args.root)
        if any({label for _, label in group} != {0, 1} for group in (train, test)):
            raise ValueError('Both splits need examples of both classes')
        weights = fit(train)
        cm = np.zeros((2, 2), dtype=int)
        for values, label in test:
            prediction = int(np.dot([1, *values], weights) >= 0)
            cm[label, prediction] += 1
        print(f'Train: {len(train)} | Test: {len(test)}')
        print('Rows: actual noise/drone. Columns: predicted noise/drone.')
        print(cm)
        print(f'Accuracy: {cm.trace() / len(test):.2%}')
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump({'lags': LAGS, 'weights': weights.tolist()}, stream, indent=2)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
