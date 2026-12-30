![Human Activity Recognition Research Overview](har_research_banner.webp)



# Smartphone-Based Human Activity Recognition: SVM vs ANN

## Project Overview

This research presents a comparative analysis of a Radial Basis Function Support Vector Machine (SVM) and an Artificial Neural Network (ANN) based on a Multilayer Perceptron (MLP) for smartphone-based human activity recognition.

The study evaluates classification performance, participant generalisation, hyperparameter optimisation, noise robustness and computational efficiency using the UCI Human Activity Recognition dataset.

## Research Questions

1. Which model achieves higher classification performance?
2. How effectively do the models generalise to previously unseen participants?
3. How does hyperparameter optimisation affect classification performance?
4. How robust are the models against controlled artificial feature noise?
5. What trade-offs exist between classification performance and computational efficiency?

## Dataset

The project uses a modified version of the UCI Human Activity Recognition Using Smartphones dataset.

Dataset location:

`data/UCI_HAR_Feature_Names_Fixed (2).zip`

The archive contains modified feature names. Its name and contents should remain unchanged to preserve compatibility and reproducibility.

| Dataset characteristic | Value |
|---|---:|
| Total samples | 10,299 |
| Training samples | 7,352 |
| Independent test samples | 2,947 |
| Features | 561 |
| Total participants | 30 |
| Training participants | 21 |
| Test participants | 9 |
| Activity classes | 6 |

The six activity classes are:

- Walking
- Walking upstairs
- Walking downstairs
- Sitting
- Standing
- Laying

Training and test participants are separate, allowing evaluation on previously unseen individuals.

## Research Methodology

The experimental design includes four model configurations:

- Baseline SVM
- Optimised SVM
- Baseline ANN
- Optimised ANN

Both model families use StandardScaler within their training pipelines. Model development uses five-fold GroupKFold cross-validation to maintain participant separation between training and validation folds.

The main experimental settings are:

| Configuration | Value |
|---|---|
| Random seed | 42 |
| Cross-validation | Five-fold GroupKFold |
| Primary evaluation metric | Macro F1-score |
| Optimisation method | Random search |
| Candidates per model family | 40 |
| Cross-validation fits per search | 200 |
| Total optimisation fits | 400 |
| Independent test samples | 2,947 |
| Noise distribution | Gaussian |
| Noise standard deviations | 0.00, 0.01, 0.05, 0.10, 0.20 |
| Statistical significance level | 0.05 |
| Multiple comparison correction | Holm |

Independent test data are excluded from hyperparameter selection.

## Experimental Evaluation

The research evaluates the following areas:

1. Baseline SVM classification.
2. Baseline ANN classification.
3. SVM hyperparameter optimisation.
4. ANN hyperparameter optimisation.
5. Independent test performance.
6. Participant-level generalisation.
7. Controlled feature noise robustness.
8. Computational efficiency.
9. Per-class classification performance.
10. Statistical significance and effect sizes.

## System Requirements

The project was developed and evaluated using:

- Windows 11
- Python 3.13.5
- Visual Studio Code
- Git

The required Python libraries are listed in `requirements.txt`.

| Library | Version |
|---|---|
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| Scikit-learn | 1.8.0 |
| Pandas | 2.2.3 |
| Matplotlib | 3.10.8 |
| Joblib | 1.5.3 |
| Threadpoolctl | 3.6.0 |

## Installation

### Step 1: Download the Repository

Clone the repository using Git:

```powershell
git clone https://github.com/Ozgurserin1/Human-Activity-Recognition-SVM-ANN.git
cd Human-Activity-Recognition-SVM-ANN
```

Alternatively, select **Code > Download ZIP** on GitHub, extract the archive and open the extracted project folder in Visual Studio Code.

### Step 2: Create a Python Virtual Environment

Install Python 3.13 before continuing. Python 3.13.5 is recommended to match the development environment.

On Windows PowerShell, run:

```powershell
py -3.13 -m venv .venv
```

### Step 3: Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Check the Experimental Status

```powershell
.\.venv\Scripts\python.exe run_experiments.py --status
```

### Step 5: Preview the Execution Plan

```powershell
.\.venv\Scripts\python.exe run_experiments.py --dry-run
```

### Step 6: Run Pending Experiments

```powershell
.\.venv\Scripts\python.exe run_experiments.py --pending
```

On Linux or macOS, create the virtual environment using:

```bash
python3.13 -m venv .venv
```

Replace the Windows Python interpreter path with `.venv/bin/python`.

The supplied downstream experimental records were produced on Windows 11 with Python 3.13.5. Linux and macOS execution have not been independently validated.

## Running Experiments

The main experiment runner is:

`run_experiments.py`

| Command | Description |
|---|---|
| --status | Displays the current experimental status |
| --dry-run | Previews the execution plan without training |
| --pending | Executes missing stages and dependent stages |
| --all | Schedules all nine downstream experimental stages |
| --help | Displays available command-line options |

The downstream execution order is:

1. SVM optimisation.
2. ANN optimisation.
3. Independent test evaluation.
4. Participant generalisation.
5. Noise robustness.
6. Computational efficiency.
7. Per-class analysis.
8. Statistical analysis.
9. Scientific figure generation.

The runner requires valid baseline results and trained baseline models.

The `--all` option retains existing baseline models and compatible optimisation checkpoints. It does not perform a completely fresh end-to-end retraining process.

The `--pending` option runs missing stages and dependent stages. Scientific figure generation is always scheduled.

Optimisation checkpoints record completed cross-validation folds. If execution is interrupted, run `--pending` again to resume compatible optimisation searches.

Do not delete checkpoint files unless deliberately restarting an optimisation search. Other interrupted experimental stages may restart from the beginning.

Execution logs are stored in the `logs/` directory.

Only load trusted model files because Joblib deserialisation can execute code.

## Automated Verification Tests

The repository includes automated verification tests in:

`tests/test_reproducibility.py`

These tests are designed to check:

- Dataset SHA-256 integrity.
- Dataset dimensions and feature values.
- Training and test participant separation.
- Independent prediction record integrity.
- Classification metric consistency.
- Saved model integrity and prediction reproducibility.
- Scientific figure manifest integrity.

To run the verification tests on Windows:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Linux or macOS:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

These tests verify the supplied research artefacts and saved model predictions. They do not replace a complete independent retraining experiment.

## Project Structure

```text
Human-Activity-Recognition-SVM-ANN/
|
|-- checkpoints/
|-- data/
|-- docs/
|   `-- prior_scientific_outputs/
|-- experiments/
|-- figures/
|-- logs/
|-- models/
|-- results/
|-- src/
|-- tables/
|-- tests/
|-- .gitattributes
|-- .gitignore
|-- README.md
|-- requirements.txt
`-- run_experiments.py
```

| Directory | Description |
|---|---|
| checkpoints/ | Optimisation recovery records |
| data/ | Modified UCI HAR dataset archive |
| docs/ | Supporting scientific documentation and prior outputs |
| experiments/ | Optimisation, evaluation and visualisation scripts |
| figures/ | Scientific figures in PNG, SVG and PDF formats |
| logs/ | Experimental execution logs |
| models/ | Four saved fitted machine learning models |
| results/ | Experimental results in JSON and CSV formats |
| src/ | Baseline SVM and ANN implementation |
| tables/ | Scientific result tables and figure manifest |
| tests/ | Automated reproducibility and integrity tests |

## Main Experimental Results

| Model | Test Accuracy (%) | Test Macro F1 (%) | Mean Batch Inference (s) | Macro F1 at Noise Sigma = 0.20 (%) |
|---|---:|---:|---:|---:|
| Baseline SVM | 95.22 | 95.15 | 2.34393 | 55.03 |
| Optimised SVM | 96.06 | 96.04 | 1.02058 | 88.49 |
| Baseline ANN | 95.11 | 95.09 | 0.01812 | 87.00 |
| Optimised ANN | 94.54 | 94.55 | 0.02286 | 88.14 |

### Classification Performance

The optimised SVM achieved the highest observed independent test macro F1-score of 96.04%.

![Independent Test Macro F1](figures/independent_f1.png)

### Participant Generalisation

Participant-level evaluation examines model performance across nine previously unseen test participants.

![Participant Generalisation](figures/participant_performance.png)

### Hyperparameter Optimisation

Hyperparameter optimisation improved the independent test macro F1-score of the SVM but reduced that of the ANN.

This demonstrates that improved model selection performance does not necessarily guarantee improved independent test performance.

### Noise Robustness

Controlled Gaussian noise was applied to extracted input features to evaluate model robustness under artificial feature corruption.

The optimised SVM achieved the highest absolute macro F1-score at the maximum evaluated noise level.

![Noise Robustness](figures/noise_robustness.png)

### Computational Efficiency

The baseline ANN achieved the fastest mean batch inference time for 2,947 test samples.

The results demonstrate a trade-off between classification performance and computational efficiency.

The inference time figure uses a logarithmic scale to improve comparison between models with substantially different execution times.

![Batch Inference Time](figures/inference_time.png)

### Statistical Analysis

Four paired participant-level Wilcoxon comparisons were evaluated using Holm correction for multiple comparisons.

None of the four comparisons reached statistical significance after correction at a significance level of 0.05.

This finding does not establish statistical equivalence between the models.

### Experimental Result Files

The supporting experimental records are available through the following files:

- [Independent Test Results](tables/independent_test.csv)
- [Computational Efficiency](results/efficiency_summary.json)
- [Noise Robustness](results/noise_summary.json)
- [Statistical Analysis](results/statistical_results.csv)
- [Scientific Figure Manifest](tables/generated_figure_manifest.csv)

## Main Research Findings

The experimental results indicate that:

- The optimised SVM achieved the highest observed independent classification performance.
- The optimised SVM demonstrated strong participant-level generalisation.
- Hyperparameter optimisation did not consistently improve both model families.
- The optimised SVM achieved the highest absolute performance at the maximum evaluated noise level.
- The baseline ANN provided the fastest batch inference.
- No single model demonstrated superiority across every evaluation criterion.

The findings highlight the importance of evaluating machine learning models using multiple performance dimensions rather than classification accuracy alone.

## Experimental Reproducibility

The repository provides:

- The modified research dataset.
- Baseline model implementations.
- Hyperparameter optimisation scripts.
- Four fitted machine learning models.
- Optimisation checkpoints.
- Independent test predictions.
- Experimental result files.
- Scientific figures and tables.
- Automated verification tests.
- Pinned Python dependencies.
- Experimental execution logs.

The supplied records include baseline cross-validation, both 200-fit optimisation searches, independent evaluation and downstream experimental analyses.

The runner status check provides file-level readiness information. It does not establish that the entire training process has been independently reproduced from scratch.

Full clean-environment end-to-end validation is pending.

Hardware and software versions should be recorded when repeating computational efficiency experiments.

## Research Limitations

The findings should be interpreted in consideration of the following limitations:

1. The evaluation uses a single human activity recognition dataset.
2. Independent evaluation includes only nine test participants.
3. Hyperparameter optimisation uses a finite search budget.
4. Model development uses a fixed random seed.
5. Gaussian noise represents artificial feature corruption rather than actual sensor failure.
6. The experiments use extracted features rather than raw smartphone sensor signals.
7. Computational efficiency measurements depend on the hardware and software environment.
8. Python-traced memory does not represent total process memory.
9. The participant sample size limits statistical power.
10. Optimisation selection scores are not nested cross-validation estimates.
11. No smartphone deployment or energy consumption benchmark was performed.
12. Full clean-environment end-to-end retraining has not been independently validated.

## Dataset Attribution

The original dataset is attributed to Anguita et al. through the UCI Machine Learning Repository.

The supplied archive contains modified feature names and should not be treated as an unchanged copy of the original dataset.

Original dataset:

[Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)

Dataset DOI:

https://doi.org/10.24432/C54S4K

The original dataset record provides attribution and licensing information.

### Dataset SHA-256

```text
6b7d13c6fd0bf1f4eba644444bb772e6a48bb7a7f1595ff8c1d40d216ed1e4a7
```

## Academic References

1. Anguita, D. et al. (2013). Human Activity Recognition Using Smartphones. UCI Machine Learning Repository.  
   https://doi.org/10.24432/C54S4K

2. Cortes, C. and Vapnik, V. (1995). Support-vector networks. Machine Learning, 20, pp. 273–297.  
   https://doi.org/10.1007/BF00994018

3. Bergstra, J. and Bengio, Y. (2012). Random Search for Hyper-Parameter Optimization. Journal of Machine Learning Research, 13, pp. 281–305.  
   https://jmlr.org/papers/v13/bergstra12a.html

4. Goodfellow, I., Bengio, Y. and Courville, A. (2016). Deep Learning. MIT Press.  
   https://www.deeplearningbook.org/

5. Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics, 6(2), pp. 65–70.  
   https://www.jstor.org/stable/4615733

6. Scikit-learn. Machine Learning in Python: Documentation.  
   https://scikit-learn.org/stable/

7. SciPy. Wilcoxon Signed-Rank Test: Documentation.  
   https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html

## Project Information

| Property | Details |
|---|---|
| Project | Human Activity Recognition |
| Research approach | Comparative machine learning study |
| Models | SVM and ANN |
| Programming language | Python |
| Version | 1.0.0 |
| Repository visibility | Public |

---

This repository supports an academic investigation into classification performance, generalisation, robustness and computational efficiency in smartphone-based human activity recognition.
