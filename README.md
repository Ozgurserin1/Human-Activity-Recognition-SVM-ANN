# Smartphone-Based Human Activity Recognition: SVM vs ANN

## Project overview
This research compares an RBF support vector machine (SVM) and a multilayer perceptron (ANN) for six smartphone-based human activities, considering classification performance, generalisation, robustness and computational efficiency.

## Research questions
1. Which model achieves higher classification performance?
2. How well do the models generalise to unseen participants?
3. How does hyperparameter optimisation affect performance?
4. How robust are the models to controlled artificial feature noise?
5. What are the trade-offs between performance and computational cost?

## Dataset and methodology
The supplied modified UCI HAR archive is `data/UCI_HAR_Feature_Names_Fixed (2).zip`. Keep its name and contents unchanged. It contains 561 features, 7,352 training samples and 2,947 independent test samples. Training and test participants are separate (21 and 9). The activities are walking, walking upstairs, walking downstairs, sitting, standing and laying. Both pipelines use StandardScaler, five-fold GroupKFold and seed 42. Each optimisation evaluates 40 candidates over five folds using macro F1. Test data are excluded from parameter selection.

## Installation (Windows PowerShell)
Install Python 3.13 (the development environment uses 3.13.5), extract the project ZIP and open its root directory in VS Code. Run:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_experiments.py --status
.\.venv\Scripts\python.exe run_experiments.py --dry-run
.\.venv\Scripts\python.exe run_experiments.py --pending
```

On Linux/macOS, create the environment with `python3.13 -m venv .venv` and replace the Windows interpreter path with `.venv/bin/python`. The supplied downstream experiment records were produced on Windows 11 with Python 3.13.5. Linux/macOS execution is not claimed to have been validated.

## Running experiments
`--status` and `--dry-run` inspect the execution plan without training. `--pending` runs missing stages and dependent stages; figure generation always runs. `--all` schedules all nine downstream stages, but retains existing baseline models and compatible optimisation checkpoints; it is not a clean retraining command. The runner requires valid baseline results and models. Only load trusted model files because joblib deserialisation can execute code.

The order is SVM optimisation, ANN optimisation, independent test, participant generalisation, noise robustness, computational efficiency, per-class analysis, statistical analysis and figure generation. The runner stops on stage failure. Optimisation checkpoints record completed folds; after interruption, run `--pending` again. Do not delete checkpoints unless deliberately restarting a search. Other interrupted stages may restart from the beginning. Logs are stored in `logs/`.

## Project structure
| Directory | Contents |
|---|---|
| data/ | Modified dataset archive |
| src/ | Baseline model code |
| experiments/ | Optimisation, evaluation and visualisation scripts |
| models/ | Saved fitted models |
| results/ | JSON and CSV experimental results |
| checkpoints/ | Optimisation recovery records |
| figures/ | PNG, SVG and PDF figures |
| tables/ | CSV tables and figure manifest |
| logs/ | Execution logs |
| tests/, config/, docs/ | Reserved for further validation and documentation |

## Main experimental results

| Model | Test accuracy (%) | Test macro F1 (%) | Mean batch inference (s) | Macro F1 at noise σ = 0.20 (%) |
|---|---:|---:|---:|---:|
| Baseline SVM | 95.22 | 95.15 | 2.34393 | 55.03 |
| Optimised SVM | 96.06 | 96.04 | 1.02058 | 88.49 |
| Baseline ANN | 95.11 | 95.09 | 0.01812 | 87.00 |
| Optimised ANN | 94.54 | 94.55 | 0.02286 | 88.14 |

The optimised SVM achieved the highest observed independent test macro F1. The baseline ANN had the fastest batch inference (2,947 samples). None of the four paired participant-level Wilcoxon comparisons was significant after Holm correction at α = 0.05; this does not establish equivalence. Optimisation improved SVM test macro F1 but reduced ANN test macro F1.

Sources: [independent test](tables/independent_test.csv), [efficiency](results/efficiency_summary.json), [noise](results/noise_summary.json), [statistical analysis](results/statistical_results.csv).

![Independent test macro F1](figures/independent_f1.png)

![Noise robustness](figures/noise_robustness.png)

![Batch inference time](figures/inference_time.png)

## Experimental status and reproducibility
Baseline cross-validation, both 200-fit optimisation searches, independent evaluation and downstream analysis results are supplied, together with four fitted models. The runner status check confirms the dataset and baseline records and schedules only figure generation. This is a file-level readiness check, not a fresh end-to-end training test. The pinned dependencies reflect the development environment; hardware and software versions should be recorded when running the experiments. Timings depend on hardware. Noise is applied to extracted features, not raw sensor signals. The nine test participants limit statistical power. Python-traced memory is not total process RAM. Full clean-environment end-to-end validation is pending. The optimisation selection scores are not nested cross-validation estimates. No smartphone deployment or energy benchmark was performed.

## Dataset attribution

The dataset is attributed to Anguita et al. through the UCI Machine Learning Repository. The supplied archive uses modified feature names. See the [original dataset record](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) for attribution and licensing information. Dataset SHA-256: `6b7d13c6fd0bf1f4eba644444bb772e6a48bb7a7f1595ff8c1d40d216ed1e4a7`.

## References
- Anguita et al. (2013), Human Activity Recognition Using Smartphones, UCI Machine Learning Repository: https://doi.org/10.24432/C54S4K
- Cortes and Vapnik (1995), Support-vector networks: https://doi.org/10.1007/BF00994018
- Bergstra and Bengio (2012), Random Search for Hyper-Parameter Optimization: https://jmlr.org/papers/v13/bergstra12a.html
- Scikit-learn documentation: https://scikit-learn.org/stable/
