<h1 align="center">🍷 Wine Quality Classification</h1>

<p align="center">
  <strong>CMPE 188 Class Project</strong><br>
  CMPE 188 · Team 11 · San José State University · Fall 2026
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?logo=python&amp;logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&amp;logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Google_Colab-F9AB00?logo=googlecolab&amp;logoColor=white" alt="Google Colab">
</p>

---

## 🎯 About

This project predicts whether a wine is good quality from its chemical properties. See the [Team 11 presentation](https://docs.google.com/presentation/d/18gq7cjqfk_lJ52AWhWXVsAPWWOuWQL_fbXupHSH1BEg/edit) for the model comparison and feature experiments.

| Quality score | Binary target      |
| :------------ | :----------------- |
| ≥ 6           | `good_quality = 1` |
| < 6           | `good_quality = 0` |

## 📊 Dataset

[`data/10_wine_quality_train.csv`](data/10_wine_quality_train.csv)

| Samples | Input features | Good quality (1) | Lower quality (0) |
| :-----: | :------------: | :--------------: | :---------------: |
|  5,522  |   11 numeric   |      3,496       |       2,026       |

The binary label is already supplied; the original `quality` score is absent. Keep the CSV unchanged and exclude `good_quality` from model inputs.

## 🧹 Data Preprocessing

Run [`src/preprocessing.py`](src/preprocessing.py) as a module from the root:

```bash
python -m src.preprocessing
```

The `prepare_data()` function cleans and splits the dataset before model training.

| Step            | Details                                                                 |
| :-------------- | :---------------------------------------------------------------------- |
| Duplicate rows  | Removed 868 duplicates, leaving 4,654 rows.                             |
| Missing values  | Checked each column; no missing values were found.                      |
| Input features  | All 11 features are numeric; no encoding is needed.                     |
| Data splits     | Stratified 60% training, 20% validation, and 20% test.                   |
| Feature scaling | Fit `StandardScaler` on training data only; transform the other splits. |

**Data split sizes**

| Training | Validation | Test |
| -------: | ---------: | ---: |
| **2,792** | **931** | **931** |

Stratified splitting keeps the class ratio similar across the three sets. Fitting the scaler only on the training set helps avoid data leakage. The function returns the scaled feature sets, target labels, fitted scaler, and feature names.

## 🔎 Correlation Analysis

Run [`src/correlation_analysis.py`](src/correlation_analysis.py) as a module from the root:

```bash
python -m src.correlation_analysis
```

The analysis uses the training split to calculate Pearson correlations between the input features and `good_quality`. It prints the correlations sorted by absolute value and saves a correlation heatmap to `results/correlation_heatmap.png`.

**Top 5 correlations with `good_quality`**

| Feature            | Correlation |
| :----------------- | ----------: |
| `alcohol`          |       0.424 |
| `density`          |      -0.316 |
| `volatile_acidity` |      -0.298 |
| `chlorides`        |      -0.188 |
| `citric_acid`      |       0.091 |

Alcohol has the strongest positive correlation with good quality in this analysis. Density and volatile acidity have negative correlations. These are linear associations, not evidence of causation.

**Correlation heatmap**

![Wine Quality Correlation Heatmap](results/correlation_heatmap.png)

The heatmap shows the correlations among the 11 chemical features and the target. Red indicates positive correlation; blue indicates negative correlation.

> Heatmap generation uses Matplotlib. If it is not installed, run `python -m pip install matplotlib`.

## 📂 Project Structure

```text
├── data/                          # given training data and documentation
│   ├── 10_wine_quality_train.csv
│   └── README.md                  # ideas and observations about the data
├── notebooks/                     # Google Colab notebooks (empty for now)
├── results/                       # saved analysis plots
│   └── correlation_heatmap.png
├── src/                           # reusable Python code
│   ├── correlation_analysis.py    # feature correlation analysis and heatmap
│   ├── evaluate.py                # model evaluation
│   ├── preprocessing.py           # data preparation
│   ├── save_model.py              # save models, recipes, and split indexes
│   ├── tests/                     # tests for src files
│   │   ├── test_evaluate.py
│   │   ├── test_preprocessing.py
│   │   └── test_save_model.py
│   └── train.py                   # model creation and training
├── local_experiments/             # local model experiments (ignored by git)
├── experiments/                   # experiments we want to keep
├── .gitignore
├── pytest.ini                     # pytest settings
├── requirements.txt               # dependencies
├── requirements-dev.txt           # test dependencies
└── README.md
```

## 🚀 Getting Started

Use `Python 3.11+`. Create the venv once from the repo root, then activate it whenever you open a new terminal:

Windows and WSL need separate virtual environments.

**Linux/macOS/WSL**

```bash
python3 -m venv .venv        # create the venv
source .venv/bin/activate   # enter the venv
```

**Windows (PowerShell)**

```powershell
python -m venv venv             # create the venv
.\venv\Scripts\Activate.ps1     # enter the venv
```

After activating, choose one:

| Setup       | Includes                    | Install command                                 |
| :---------- | :-------------------------- | :---------------------------------------------- |
| Training    | Training libraries          | `python -m pip install -r requirements.txt`     |
| Development | Training libraries + pytest | `python -m pip install -r requirements-dev.txt` |

> The development install includes the training dependencies. You only need one install.

To leave the environment, run `deactivate`.

## 🧠 Training

Run [`src/train.py`](src/train.py) as a module from the root:

| Flag       | Required | Values                                                                          |
| :--------- | :------: | :------------------------------------------------------------------------------ |
| `--model`  |   Yes    | `logistic`, `forest`, or `svm`                                                  |
| `--name`   |   Yes    | A unique name for your model; ex: `logistic-v1`                                 |
| `--params` |    No    | Model settings as JSON; parameters you don't provide use scikit-learn defaults. |

Ex: Logistic regression model

**Windows (PowerShell)**

```powershell
python --% -m src.train --model logistic --name logistic-v1 --params "{\"C\": 0.5, \"max_iter\": 1000}"
```

`--%` and the escaped quotes keep PowerShell from changing the JSON argument.

**Linux/macOS/WSL**

```bash
python -m src.train --model logistic --name logistic-v1 --params '{"C": 0.5, "max_iter": 1000}'
```

For more help:

```bash
python -m src.train --help
```

Training shows colored stages, a spinner while fitting, and the files saved for the run.

Each run creates its own folder:

```text
local_experiments/
└── <experiment_name>/             # experiment name
    ├── model.joblib               # model file
    ├── scaler.joblib              # fitted scaler
    ├── recipe.json                # feature names and model/scaler settings
    ├── split_indices.json         # train, validation, and test row indexes
    ├── validation_metrics.json    # validation scores and confusion matrix
    ├── test_metrics.json          # added after evaluation with --split test
    └── README.md                  # folder summary
```

The `local_experiments/` folder is ignored by git. Copy experiment folders into `experiments/` if you want to keep and commit them.

## 📊 Evaluation

Run from the repository root:

| Flag           | Required | Values                            |
| :------------- | :------: | :-------------------------------- |
| `--experiment` |   Yes    | Saved experiment folder.          |
| `--split`      |    No    | `validation` (default) or `test`. |

**Validation**

Ex:

```bash
python -m src.evaluate --experiment local_experiments/logistic-v1
```

**Final test evaluation**

Ex:

```bash
python -m src.evaluate --experiment local_experiments/logistic-v1 --split test
```

Evaluation reports accuracy, precision, recall, F1, and a confusion matrix. Each split has its own json file containing its metrics, and both json files get added to the experiment README.

## Results

The three models were compared on the same 931 validation examples. Precision, recall, and F1 use `good_quality = 1` as the positive class.

We manually tried different hyperparameter values for logistic regression, random forest, and SVM and compared their performance on the validation split. The table shows the selected configurations. We left the exploratory model files out of the repository.

| Model | Accuracy | Precision | Recall | F1 |
| :---- | -------: | --------: | -----: | -: |
| Logistic regression (`C=1`) | 74.1% | 77.0% | 83.7% | 0.802 |
| [Random forest, 500 trees](experiments/forest-500-candidate-v1/validation_metrics.json) | **77.8%** | 79.4% | **87.2%** | **0.831** |
| [Balanced RBF SVM, `C=2`, `gamma=0.1`](experiments/svm-balanced-candidate-v1/validation_metrics.json) | 76.5% | **84.1%** | 77.1% | 0.804 |

Random forest led on validation accuracy and F1. The balanced SVM had higher precision, incorrectly labeling 85 lower-quality wines as good compared with 132 for the forest. Removing features or filtering outliers in the presentation experiments did not improve on the full-feature forest.

Model-level interpretability is future work. The correlation heatmap describes relationships in the training data.

### Fairness audit by alcohol content

We evaluated the saved random forest on its 931 held-out test wines. We split the wines at the training-set median alcohol content (10.4%) to check whether wines with different alcohol levels received equally reliable quality labels. Each rate is calculated within its actual quality class.

| Alcohol content | Wines | Lower-quality wines called good (FPR) | Good wines called lower-quality (FNR) |
| :-------------- | ----: | ------------------------------------: | ------------------------------------: |
| ≤ 10.4%         | 472   | 63/249 (25.3%)                        | 85/223 (38.1%)                        |
| > 10.4%         | 459   | 76/98 (77.6%)                         | 9/361 (2.5%)                          |

The forest was more likely to overrate lower-quality wines above the median and to underrate good wines at or below it. If the model screened wines for review, good lower-alcohol wines could be missed more often. The dataset contains chemical measurements and quality labels, so this audit measures error disparities between wine subgroups. It does not measure fairness across people or producers. The results describe the saved model at its existing decision rule.

<details>
<summary>Reproduce the audit</summary>

```bash
python - <<'PY'
import pandas as pd
from sklearn.metrics import confusion_matrix
from src.evaluate import DATA_PATH, load_evaluation_data, load_experiment

model, scaler, recipe, splits = load_experiment("experiments/forest-500-candidate-v1")
X, y = load_evaluation_data(recipe, splits, split="test")
cutoff = pd.read_csv(DATA_PATH).loc[splits["train"], "alcohol"].median()
predicted = model.predict(scaler.transform(X))

print(f"Training median alcohol: {cutoff:g}%")
for name, mask in (("At or below median", X["alcohol"] <= cutoff),
                   ("Above median", X["alcohol"] > cutoff)):
    tn, fp, fn, tp = confusion_matrix(y[mask], predicted[mask], labels=[0, 1]).ravel()
    print(f"{name}: {mask.sum()} wines, FPR {fp}/{tn + fp} ({fp / (tn + fp):.1%}), "
          f"FNR {fn}/{fn + tp} ({fn / (fn + tp):.1%})")
PY
```

</details>

## 🧪 Tests

**Test files**

| File                                                       | Tests                                                                  |
| :--------------------------------------------------------- | :--------------------------------------------------------------------- |
| [`test_save_model.py`](src/tests/test_save_model.py)       | Model saving, overwrite protection, and run name validation.           |
| [`test_evaluate.py`](src/tests/test_evaluate.py)           | Metrics, validation/test row loading, and saved-run evaluation.        |
| [`test_preprocessing.py`](src/tests/test_preprocessing.py) | Split sizes, feature selection, scaling, class ratios, and no overlap. |

**Run tests**

With development dependencies installed and venv active, run from the repository root:

```bash
python -m pytest
```

To run only the preprocessing tests:

```bash
python -m pytest src/tests/test_preprocessing.py -v
```

## AI assistance

We used AI for general guidance, drafting and revising documentation, and help writing some tests.
