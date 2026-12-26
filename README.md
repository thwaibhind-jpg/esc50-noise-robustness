# Robustness of SVM and CNN classifiers to background noise (ESC-50)

Course project, Introduction to Deep Learning, MSc in AI and Data Analytics, Palestine Ahliya University.
Author: Hind Mustafa Thwaib (thwaibhind@gmail.com). Instructor: Dr. Haytham Hijazi.

**Research question.** How does background noise at different levels affect the accuracy of SVM and CNN classifiers on environmental sounds?
Hypothesis (written before the experiments): the CNN is more robust. **Result: not supported** when the models are trained on clean audio only.

## Main findings (ESC-50, 5-fold cross-validation, noise added to the test clips only)

| Test | SVM | CNN (4 conv layers) | CNN trained with noisy copies |
|---|---|---|---|
| Clean | 0.490 | 0.686 | 0.700 |
| 20 dB SNR | 0.352 | 0.501 | 0.694 |
| 10 dB SNR | 0.205 | 0.282 | 0.672 |
| 5 dB SNR (not used in training) | 0.101 | 0.150 | 0.648 |
| 0 dB SNR | 0.037 | 0.066 | 0.593 |

Chance level is 0.02. Means over 5 folds (SVM) and 15 runs (CNN: 5 folds x 3 seeds); standard deviations are in `results/results_main.csv`.

- Both models lose most of their accuracy under noise. Relative to their clean accuracy, the CNN is not more robust than the SVM.
- Clean-trained models send noisy clips to a noise-like "sink" class (19% of the CNN's predictions at 10 dB are "rain"; 87% for pure white noise).
- Changing the learning rate (1e-2, 1e-4) or removing a layer lowered the accuracy; 4 layers was best on the validation set (`results/results_lr_depth.csv`).
- Tuning the SVM (C and gamma on a validation split) did not improve it, and a bidirectional LSTM (our own untuned design, 1 seed) was less accurate than both the SVM and the CNN (`results/results_svm_lstm.csv`).
- Adding the ingredients of Wang et al. one at a time (BatchNorm, SpecAugment, mixup, CNN10-style network) helped only partly; the best clean-trained network reached 0.099 at 0 dB, far from the 0.712 they report for a different recipe. We could not reproduce their learning-rate recipe (`results/results_ladder.csv`).

## How to reproduce (3 steps)

The experiments were run in Google Colab (T4 GPU) with Google Drive as storage (`/content/drive/MyDrive/esc50_project`).

1. **Get the data and set up.** Download ESC-50 (https://github.com/karolpiczak/ESC-50), mount Google Drive, and `pip install -r requirements.txt`.
2. **Prepare the data and run the SVM.** `code/01_prepare_data.py` downloads ESC-50 and builds the log-Mel arrays (clean and noisy test versions, SNR 20/10/5/0 dB and pure white noise); `code/02_svm_baseline.py` extracts the MFCC statistics and runs the SVM baseline. Noise is white Gaussian: `p_noise = p_signal / 10^(SNR/10)`, with a fixed random seed per clip.
3. **Run the experiments.** In Colab, run in order: `code/cnn_main.py` (main experiment; set `N_CONV` to 3 or 4), `code/lr_depth_study.py` (learning rate and depth), `code/ladder.py` (steps toward the recipe of Wang et al.), `code/svm_tuning.py` (SVM C and gamma), `code/lstm.py` (BiLSTM baseline), then `code/make_figures.py` for the figures. Results are saved to Drive and summarized in `results/`.

## Repository structure

- `code/`: the scripts that produced the results (written as Colab cells; paths point to Drive)
- `notebooks/`: the author's original Colab notebooks (exported as .py), kept as a record
- `results/`: result tables as CSV (mean accuracy and standard deviation)
- `figures/`: figures used in the paper and the poster
- `docs/`: paper and poster

## Limitations

Synthetic white Gaussian noise only; one dataset; the ladder, the learning-rate and the depth studies use one seed per configuration; the SVM was tuned only over a small grid and the LSTM is a single untuned design; interactions between factors were not tested; the validation split is clean, so model selection reflects clean accuracy, not robustness.
Small differences between runs (about 0.01 to 0.03) can occur because of GPU non-determinism even with fixed seeds.

## Data

ESC-50 by K. J. Piczak, license CC BY-NC 3.0 (non-commercial use); each clip is also under its own Freesound license (CC0 or CC BY). Dataset DOI: 10.7910/DVN/YDEPUT. Not redistributed here.

## References

1. K. J. Piczak, "ESC: Dataset for environmental sound classification," ACM Multimedia, 2015.
2. K. J. Piczak, "Environmental sound classification with convolutional neural networks," IEEE MLSP, 2015.
3. J. Salamon and J. P. Bello, "Deep convolutional neural networks and data augmentation for environmental sound classification," IEEE Signal Process. Lett., 24(3), 2017.
4. H. Wang et al., "Environmental sound classification with parallel temporal-spectral attention," arXiv:1912.06808.

## Use of AI

An AI assistant (Claude, Anthropic) was used to explain concepts, help draft and review code, and edit English, as allowed by the course policy. All experiments were run by the author, who is responsible for the content.

## License

Code: MIT (see `LICENSE`). Dataset: see above.
