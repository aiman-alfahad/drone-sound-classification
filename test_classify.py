import tempfile
import unittest
import wave
from pathlib import Path

from classify import features, predict


class TestClassifier(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'test.wav'

    def write(self, data, rate=24000):
        with wave.open(str(self.path), 'wb') as wav:
            wav.setparams((1, 2, rate, 0, 'NONE', ''))
            wav.writeframes(data)

    def test_silence(self):
        self.write(bytes(48000))
        with self.assertRaisesRegex(ValueError, 'Silent'):
            predict(self.path)

    def test_rate(self):
        self.write(bytes(48000), 44100)
        with self.assertRaisesRegex(ValueError, '24000'):
            predict(self.path)

    def test_truncated(self):
        self.write(bytes(48000))
        self.path.write_bytes(self.path.read_bytes()[:-2])
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            predict(self.path)

    def test_normalized_features(self):
        self.write(bytes(24000) + bytes([1, 0]) * 12000)
        first = features(self.path)
        self.assertAlmostEqual(first[0], 1 - 3 / 24000)
        label, score = predict(self.path)
        self.assertEqual(label, 'noise')
        self.assertTrue(0 < score < 0.5)
        self.write(bytes(24000) + bytes([10, 0]) * 12000)
        self.assertEqual(first, features(self.path))
