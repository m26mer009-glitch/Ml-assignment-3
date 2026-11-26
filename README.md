# Machine Learning Assignment 3 — CIFAR-10

**Sanika Bamane | M26MER009**  
M.Tech. Robotics

This project investigates MLP depth and memorization, CNN spatial structure, convolutional autoencoder representations, SVM classification, and K-means clustering on CIFAR-10. All reported results are from the supplied experiment outputs, using seed **26009**.

## Repository structure

```text
Sanika_ML_Assign_3/
├── common.py                         # Shared data, model and training utilities
├── Q1.py                             # MLP depth, learning rate and memorization
├── Q2.py                             # MLP/CNN spatial-structure experiments
├── Q3.py                             # Autoencoders, denoising and linear probes
├── Q4.py                             # SVM, boundary examples and clustering
├── cifar10_split_seed_26009.npz       # Saved training/validation indices
├── requirements.txt                  # Original dependency list
├── environment.json                  # Recorded execution environment
├── environment.txt                   # Recorded package versions
├── results/                          # CSV logs, plots, checkpoints, SVM subset
├── README.md                         # This file
└── Sanika_CVPR_Assignment3.pdf         # Report (copy into project root)
```

The CIFAR-10 data are downloaded automatically into `data/` by `common.py`. The original dataset is not included in the archive. The optional `report_source` bundle contains the LaTeX report, figures and figure-generation script; extract it separately if you want to edit the report.

## Installation

Run the following commands from the project root. A CUDA-enabled PyTorch installation is recommended for the neural-network experiments; the scripts otherwise use CPU. Install the PyTorch build suitable for your machine if needed.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Linux/macOS or Git Bash on Windows (choose the path for your OS):

```bash
# Linux/macOS
source .venv/bin/activate
# Windows Git Bash
# source .venv/Scripts/activate
```

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pandas
```

`pandas` is used by `common.py` and is present in the recorded environment but is missing from the original `requirements.txt`; install it explicitly as above or add it to that file.

The supplied `environment.json` records Python 3.13.16, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, CUDA availability and a Tesla T4 GPU. See `environment.txt` for the full recorded package inventory. These are recorded versions, not a guarantee that the same wheels are available on every machine.

## Reproduce the experiments

```bash
python Q1.py
python Q2.py
python Q3.py
python Q4.py
```

Run these in order. Q3 uses the saved clean CNN checkpoint from Q2 when present. Q4 requires the Q3 representation results and selected clean autoencoder checkpoint. Running the scripts overwrites corresponding output files in `results/`; back up the existing results first if you want to keep the submitted run unchanged. Training may be computationally intensive, particularly on CPU.

The split consists of 45,000 training images, 5,000 validation images and 10,000 official test images. The saved NPZ is reused. Models are selected by validation accuracy (supervised networks), validation MSE (autoencoders), or validation silhouette (K-means). SVM and logistic-regression scaling is fitted on training features only. Results may vary across hardware, versions and random-number implementations.

## Q1 — MLP depth and memorization

- Compare a shallow MLP (3072 → 266 → 10) and deep MLP (3072 → 256 → 128 → 10) with nearly equal parameter counts, Adam and learning rates 0.001 and 0.0003 for 20 epochs.
- Train a larger MLP for 150 epochs on 5,000 examples, with 2,500 intentionally changed labels. Track accuracy against incorrect and original labels separately.

| Selected model | Parameters | LR | Validation accuracy | Test accuracy |
|---|---:|---:|---:|---:|
| Shallow MLP | 820,088 | 0.0003 | 49.72% | 49.23% |
| Deep MLP | 820,874 | 0.0003 | 50.52% | 50.54% |

The memorization model peaks at 30.92% clean validation accuracy (epoch 20). At epoch 150, changed-label fit is 67.00% and validation accuracy is 21.90%.

Outputs: `q1_comparison.csv`, `q1_shallow_*`, `q1_deep_*`, and `q1_memorization.*` in `results/`.

## Q2 — Spatial structure and CNNs

Both architectures are trained with the same 20 epochs, learning rate 0.001, and batch size 128. Scrambling uses one fixed spatial permutation of 1,024 pixel positions; translation uses a circular four-pixel shift in both axes. The frozen clean networks are additionally tested on translated images.

| Test condition | MLP | CNN |
|---|---:|---:|
| Clean | 49.96% | 72.01% |
| Scrambled, retrained | 48.06% | 49.34% |
| Translated, retrained | 48.89% | 70.72% |
| Translated, no retraining | 31.48% | 53.99% |

Outputs: `q2_results.csv`, `q2_clean_*`, `q2_scrambled_*`, `q2_translated_*`.

## Q3 — Autoencoders and denoising

Train clean convolutional autoencoders for 30 epochs with bottleneck dimensions 32, 128 and 512. Select the lowest validation MSE, train a denoising autoencoder using Gaussian noise (standard deviation 0.25), and evaluate with a frozen CNN. Linear probes use logistic regression on frozen standardized features.

| Bottleneck | Validation MSE | Test MSE | Test linear-probe accuracy |
|---:|---:|---:|---:|
| 32 | 0.011718 | 0.011633 | 36.97% |
| 128 | 0.004824 | 0.004794 | 40.25% |
| 512 | 0.001422 | 0.001425 | 47.44% |

| Frozen CNN input | Test MSE vs. clean | Test accuracy |
|---|---:|---:|
| Clean | 0 | 72.01% |
| Corrupted | 0.048393 | 17.42% |
| Clean AE output | 0.011163 | 44.90% |
| Denoising AE output | 0.005306 | 54.59% |

Outputs: `q3_representations.csv`, `q3_denoising.csv`, and `q3_<dimension>_<denoise>.csv/.pt`. The original Q3 script does not save reconstruction image grids.

## Q4 — SVM and K-means

The representation is the selected **512-dimensional clean autoencoder encoder**, not the CNN. SVM fits a stratified 5,000-image subset and sweeps linear, polynomial and RBF kernels with C = 0.01, 0.1, 1, 10 and 100. K-means fits all training features and selects K from 5, 10, 15 and 20 by validation silhouette.

| Selected result | Value |
|---|---:|
| SVM kernel | RBF |
| C | 10 |
| SVM validation accuracy | 47.10% |
| SVM test accuracy | 46.07% |
| Support-vector fraction | 98.74% |
| K-means selected K | 5 |
| Validation silhouette | 0.007544 |
| Test adjusted Rand index (ARI) | 0.054018 |
| Test normalized mutual information (NMI) | 0.085939 |

Outputs: `q4_sweep.csv`, `q4_val.png`, `q4_support_fraction.png`, `q4_final.csv`, `q4_cluster_selection.csv`, `q4_contingency.csv`, `q4_confusion.csv`, `q4_disagreement.csv`, `q4_boundary.csv`, `q4_subset.npy`, and the original image grids `q4_pair_1_9.png`, `q4_pair_2_4.png`, `q4_pair_3_5.png`.

Class IDs: 0 airplane, 1 automobile, 2 bird, 3 cat, 4 deer, 5 dog, 6 frog, 7 horse, 8 ship, 9 truck.

## Report and reproducibility

The six-page CVPR-style PDF includes Q1–Q4 methods, tables, plots, original support-vector and boundary-case images, discussion, limitations and references. The report plots are assembled from the recorded CSV files, with no new training or invented measurements.

To rebuild the report, extract `Sanika_CVPR_Source.zip` and run from its `report_source/` directory (substitute the actual path to the project's results):

```bash
python make_figures.py ../Sanika_ML_Assign_3/results
pdflatex Sanika_CVPR_Assignment3.tex
pdflatex Sanika_CVPR_Assignment3.tex
```

The figure PDFs and PNGs are already bundled, so the figure-generation step is optional when compiling the unchanged report. The LaTeX report uses a CVPR-style layout, not the official CVPR submission class.

## GitHub submission

A repository URL and final commit hash were not provided in the original ZIP. After adding the report and README to your own repository and committing your final changes, obtain the commit hash using:

```bash
git rev-parse HEAD
git remote -v
```

Insert the correct repository URL and required commit hash in the report's title block, following your instructor's submission instructions. Avoid committing downloaded CIFAR-10 data or unnecessary environment caches.

## References

1. A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images*. University of Toronto, 2009.
2. Y. LeCun et al. Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 1998.
3. P. Vincent et al. Extracting and composing robust features with denoising autoencoders. *ICML*, 2008.
4. C. Cortes and V. Vapnik. Support-vector networks. *Machine Learning*, 1995.
5. S. Lloyd. Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 1982.
6. P. J. Rousseeuw. Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 1987.
7. L. Hubert and P. Arabie. Comparing partitions. *Journal of Classification*, 1985.
8. N. X. Vinh et al. Information theoretic measures for clusterings comparison. *JMLR*, 2010.
