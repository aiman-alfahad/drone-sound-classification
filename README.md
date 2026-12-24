# Drone Sound Classification | تصنيف أصوات الدرون

[▶ Open the interactive demo](https://aiman-alfahad.github.io/drone-sound-classification/)

A binary classifier for drone vs background noise. Python 3.10+ is sufficient for inference. The browser demo uses the same coefficients and processes WAV files locally. Try the held-out example without a recording.

## Quick start

Download the repository and run this command from its folder. Replace the filename with your own clip.

```sh
python classify.py sample.wav
python -m unittest -v
```

Use a mono, 16-bit PCM WAV at 24,000 Hz, 0.5–1 second long. The model was trained on 22,050- and 24,000-sample clips. The output is a class and a drone score. A score of 0.5 or higher selects drone. Scores are not calibrated probabilities.

## Method and evaluation

Subtract the sample mean and compute autocorrelation at 16 lags, normalized by total signal energy. Logistic regression uses full-batch gradient descent for 1,000 iterations, learning rate 0.4 and L2 coefficient 0.001 on non-intercept weights.

The private dataset contained 990 files per class. Identical WAV files were deduplicated by SHA-256, removing 249 repeated copies. One unique recording with conflicting labels was excluded. The first eight hexadecimal digits of each hash, interpreted as an integer modulo 5, select the test split when the remainder is zero. The remaining 1,365 clips were used for training.

| Actual / predicted | Noise | Drone |
| --- | ---: | ---: |
| Noise | 206 | 7 |
| Drone | 3 | 149 |

Accuracy on 365 held-out clips was **97.26%** (355 correct). This is a file-level split from one collection. Related recordings may span both splits. Independent field performance is unknown.

## Retraining

Place your WAV recordings in `bruit_data/` and `drone_data/` under a common directory. The original recordings are not distributed. Training requires NumPy. The command writes a new file, `trained.json`. To use it, replace `model.json` with that file. The demo example refers to the original model.

```sh
python -m pip install numpy
python train.py /path/to/dataset
```

## التشغيل بالعربي

نزّل المشروع وثبّت Python 3.10 أو أحدث. افتح الطرفية في مجلد المشروع وشغّل `python classify.py sample.wav` بعد استبدال اسم الملف بتسجيلك. استخدم ملف WAV أحادي القناة بصيغة PCM ‏16 بت، بتردد 24 كيلوهرتز ومدة بين نصف ثانية وثانية.

تقدر تجرب النموذج مباشرة من رابط العرض أعلى الصفحة. الملف بيتحلل داخل المتصفح. النتيجة `drone` معناها صوت درون، و`noise` معناها ضوضاء خلفية. الدقة المذكورة تخص مجموعة الاختبار الأصلية وقد تختلف مع التسجيلات الجديدة.
