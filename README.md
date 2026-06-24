# Customer Churn Predictor

End-to-end ML project that predicts whether a bank customer will churn,
using an Artificial Neural Network (ANN) trained on the `Churn_Modelling.csv`
dataset, served through a Flask web app.

The original exploratory work lives in `notebooks/` (the raw experiments and
hyperparameter-tuning notebooks). Everything in `src/` is the same logic,
refactored into a modular, production-style pipeline.

## Project structure

```
churn_prediction/
├── app.py                          # Flask app (uses PredictionPipeline)
├── train.py                        # Entry point: runs the full training pipeline
├── tune.py                         # Entry point: runs GridSearchCV hyperparameter tuning
├── setup.py                        # Makes the project pip-installable (-e .)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .gitignore
│
├── notebooks/                      # Original exploratory notebooks (kept for reference)
│   ├── 01_experiments.ipynb
│   ├── 02_hyperparameter_tuning_ann.ipynb
│   └── data/
│       └── Churn_Modelling.csv
│
├── src/
│   └── churn_predictor/
│       ├── __init__.py
│       ├── constants.py            # All magic numbers / file names / paths in one place
│       │
│       ├── logger/
│       │   └── __init__.py         # Centralized logging (file + console)
│       │
│       ├── exception/
│       │   └── __init__.py         # Custom exception with file/line context
│       │
│       ├── entity/
│       │   ├── config_entity.py    # Dataclasses: paths & params per pipeline stage
│       │   └── artifact_entity.py  # Dataclasses: outputs passed between stages
│       │
│       ├── components/             # Each pipeline stage as an independent unit
│       │   ├── data_ingestion.py
│       │   ├── data_validation.py
│       │   ├── data_transformation.py
│       │   ├── model_trainer.py
│       │   ├── hyperparameter_tuning.py
│       │   └── model_evaluation.py
│       │
│       ├── pipeline/
│       │   ├── training_pipeline.py    # Orchestrates all components, used by train.py
│       │   └── prediction_pipeline.py  # Loads artifacts, used by app.py for inference
│       │
│       └── utils/
│           └── main_utils.py       # save/load pickle, save/load numpy, read/write yaml
│
├── templates/
│   └── index.html                  # Prediction form UI
├── static/
│   └── css/style.css
│
├── artifacts/                      # Generated at training time (timestamped runs)
│   └── <MM_DD_YYYY_HH_MM_SS>/
│       ├── data_ingestion/
│       ├── data_validation/
│       ├── data_transformation/    # encoders, scaler, transformed train/test arrays
│       ├── model_trainer/          # model.h5 + tensorboard logs
│       └── model_evaluation/       # metrics.yaml
│
├── logs/                           # Rolling run logs (one file per run)
└── tests/
    └── test_components.py
```

## How the pieces fit together

1. **`constants.py`** — single source of truth for file names, column names,
   split ratios, and ANN hyperparameters. Change a value here instead of
   hunting through every component.
2. **`entity/config_entity.py`** — one dataclass per pipeline stage, each
   computing its own artifact paths under a timestamped `artifacts/` run
   folder. This is what makes every training run reproducible and
   non-destructive (old runs aren't overwritten).
3. **`entity/artifact_entity.py`** — typed outputs. `DataIngestion` returns a
   `DataIngestionArtifact`, which is passed into `DataValidation`, and so on.
   This keeps every component's inputs/outputs explicit instead of relying
   on global state.
4. **`components/`** — the actual logic, one file per stage:
   - `data_ingestion.py` — loads the raw CSV, splits train/test
   - `data_validation.py` — checks schema/nulls, writes a validation report
   - `data_transformation.py` — label-encodes `Gender`, one-hot-encodes
     `Geography`, scales features (fit only on train), saves the encoders +
     scaler as pickles
   - `model_trainer.py` — builds & trains the ANN (2 hidden layers, sigmoid
     output), with TensorBoard logging and EarlyStopping
   - `hyperparameter_tuning.py` — GridSearchCV over neuron count / layer
     count / epochs (from your `hyperparametertuningann.ipynb`), via
     `scikeras.KerasClassifier`
   - `model_evaluation.py` — accuracy, precision, recall, F1, ROC-AUC,
     written to `metrics.yaml`
5. **`pipeline/training_pipeline.py`** — chains every component together;
   `train.py` just calls `TrainingPipeline().run_pipeline()`.
6. **`pipeline/prediction_pipeline.py`** — what `app.py` actually uses. It
   auto-discovers the most recently trained `model.h5` / `scaler.pkl` /
   encoders under `artifacts/` (no path is hardcoded), and exposes a single
   `predict(ChurnData)` method.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

This also installs the project itself in editable mode (`-e .` in
`requirements.txt`, powered by `setup.py`), so `from src.churn_predictor...`
imports work anywhere in the repo.

## Train the model

```bash
python train.py
```

This runs ingestion → validation → transformation → training → evaluation,
and writes everything to a new timestamped folder under `artifacts/`.

To inspect training curves:

```bash
tensorboard --logdir artifacts/<run_timestamp>/model_trainer/tensorboard_logs
```

## (Optional) Tune hyperparameters first

```bash
python tune.py
```

Runs `GridSearchCV` over neuron count, layer count, and epochs, and writes
the best combination to `artifacts/<run_timestamp>/hyperparameter_tuning/best_params.yaml`.
Update `HIDDEN_LAYER_1_NEURONS` / `HIDDEN_LAYER_2_NEURONS` / `EPOCHS` in
`constants.py` with the winning values before your final `train.py` run.

## Run the app

```bash
python app.py
```

Visit `http://localhost:5000`. The app automatically loads the latest
trained model and preprocessing objects from `artifacts/`.

## Run with Docker

```bash
docker compose up --build
```

> Note: build a model first (`python train.py`) so `artifacts/` has
> something for the container to load — the image copies whatever is in
> `artifacts/` at build time, and the compose file also mounts it as a
> volume so newly trained models are picked up without rebuilding.

## Run tests

```bash
pytest tests/ -v
```
