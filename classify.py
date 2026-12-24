"""Classify one 24 kHz mono PCM WAV as background noise or drone."""
import argparse
import json
import math
import sys
import wave
from array import array
from pathlib import Path

MODEL = json.loads(Path(__file__).with_name('model.json').read_text(encoding='utf-8'))
LAGS = MODEL['lags']


def features(path):
    with wave.open(str(path), 'rb') as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 24000):
            raise ValueError('Expected mono 16-bit PCM at 24000 Hz')
        if not 12000 <= wav.getnframes() <= 24000:
            raise ValueError('Expected 0.5 to 1 second of audio')
        samples = array('h', wav.readframes(wav.getnframes()))
        if len(samples) != wav.getnframes():
            raise ValueError('Truncated WAV file')
    if sys.byteorder != 'little':
        samples.byteswap()
    mean = sum(samples) / len(samples)
    centered = [s - mean for s in samples]
    energy = sum(s * s for s in centered)
    if energy == 0:
        raise ValueError('Silent or constant signal')
    return [sum(a * b for a, b in zip(centered, centered[lag:])) / energy
            for lag in LAGS]


def predict(path):
    weights = MODEL['weights']
    score = weights[0] + sum(w * v for w, v in zip(weights[1:], features(path), strict=True))
    return ('drone' if score >= 0 else 'noise'), 1 / (1 + math.exp(-score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav', type=Path)
    args = parser.parse_args()
    try:
        label, score = predict(args.wav)
    except (OSError, ValueError, wave.Error, EOFError) as error:
        parser.error(str(error))
    print(f'{label} | drone score: {score:.3f}')


if __name__ == '__main__':
    main()
