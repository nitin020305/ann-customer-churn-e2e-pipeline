import os

# ============================== Pipeline ==============================
PIPELINE_NAME: str = "churn_predictor"
ARTIFACTS_DIR: str = "artifacts"

# ============================== Data ==============================
DATA_FILE_NAME: str = "Churn_Modelling.csv"
RAW_DATA_DIR: str = "raw"
TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"

TARGET_COLUMN: str = "Exited"
DROP_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
CATEGORICAL_COLUMNS_LABEL = ["Gender"]
CATEGORICAL_COLUMNS_ONEHOT = ["Geography"]

TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42

# ============================== Data Transformation ==============================
DATA_TRANSFORMATION_DIR: str = "data_transformation"
LABEL_ENCODER_GENDER_FILE_NAME: str = "label_encoder_gender.pkl"
ONEHOT_ENCODER_GEO_FILE_NAME: str = "onehot_encoder_geo.pkl"
SCALER_FILE_NAME: str = "scaler.pkl"
TRANSFORMED_TRAIN_FILE_NAME: str = "train_transformed.npy"
TRANSFORMED_TEST_FILE_NAME: str = "test_transformed.npy"

# ============================== Model Training (ANN) ==============================
MODEL_TRAINER_DIR: str = "model_trainer"
MODEL_FILE_NAME: str = "model.h5"
TENSORBOARD_LOG_DIR: str = "logs/fit"

# Default ANN architecture (can be overridden by hyperparameter tuning results)
HIDDEN_LAYER_1_NEURONS: int = 64
HIDDEN_LAYER_2_NEURONS: int = 32
LEARNING_RATE: float = 0.01
EPOCHS: int = 100
BATCH_SIZE: int = 32
EARLY_STOPPING_PATIENCE: int = 10
VALIDATION_SPLIT: float = 0.2

# ============================== Hyperparameter Tuning ==============================
HP_TUNING_DIR: str = "hyperparameter_tuning"
HP_GRID_NEURONS = [16, 32, 64, 128]
HP_GRID_LAYERS = [1, 2]
HP_GRID_EPOCHS = [50, 100]
HP_CV_FOLDS: int = 3
BEST_PARAMS_FILE_NAME: str = "best_params.yaml"

# ============================== Model Evaluation ==============================
MODEL_EVALUATION_DIR: str = "model_evaluation"
METRICS_FILE_NAME: str = "metrics.yaml"
CLASSIFICATION_THRESHOLD: float = 0.5
ACCEPTABLE_ACCURACY_SCORE: float = 0.80

# ============================== App ==============================
APP_HOST: str = "0.0.0.0"
APP_PORT: int = 5000
