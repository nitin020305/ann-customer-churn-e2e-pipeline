import os
from dataclasses import dataclass
from datetime import datetime

from src.churn_predictor.constants import (
    ARTIFACTS_DIR,
    DATA_FILE_NAME,
    RAW_DATA_DIR,
    TRAIN_FILE_NAME,
    TEST_FILE_NAME,
    TEST_SIZE,
    RANDOM_STATE,
    DATA_TRANSFORMATION_DIR,
    LABEL_ENCODER_GENDER_FILE_NAME,
    ONEHOT_ENCODER_GEO_FILE_NAME,
    SCALER_FILE_NAME,
    TRANSFORMED_TRAIN_FILE_NAME,
    TRANSFORMED_TEST_FILE_NAME,
    MODEL_TRAINER_DIR,
    MODEL_FILE_NAME,
    HIDDEN_LAYER_1_NEURONS,
    HIDDEN_LAYER_2_NEURONS,
    LEARNING_RATE,
    EPOCHS,
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    VALIDATION_SPLIT,
    HP_TUNING_DIR,
    HP_GRID_NEURONS,
    HP_GRID_LAYERS,
    HP_GRID_EPOCHS,
    HP_CV_FOLDS,
    BEST_PARAMS_FILE_NAME,
    MODEL_EVALUATION_DIR,
    METRICS_FILE_NAME,
    CLASSIFICATION_THRESHOLD,
    ACCEPTABLE_ACCURACY_SCORE,
)

TIMESTAMP: str = datetime.now().strftime("%m_%d_%Y_%H_%M_%S")


@dataclass
class TrainingPipelineConfig:
    pipeline_name: str = "churn_predictor"
    artifact_dir: str = os.path.join(ARTIFACTS_DIR, TIMESTAMP)
    timestamp: str = TIMESTAMP


training_pipeline_config = TrainingPipelineConfig()


@dataclass
class DataIngestionConfig:
    data_ingestion_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, "data_ingestion"
    )
    raw_data_path: str = os.path.join(data_ingestion_dir, RAW_DATA_DIR, DATA_FILE_NAME)
    train_file_path: str = os.path.join(data_ingestion_dir, TRAIN_FILE_NAME)
    test_file_path: str = os.path.join(data_ingestion_dir, TEST_FILE_NAME)
    test_size: float = TEST_SIZE
    random_state: int = RANDOM_STATE


@dataclass
class DataValidationConfig:
    data_validation_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, "data_validation"
    )
    validation_report_file_path: str = os.path.join(
        data_validation_dir, "validation_report.yaml"
    )


@dataclass
class DataTransformationConfig:
    data_transformation_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, DATA_TRANSFORMATION_DIR
    )
    label_encoder_gender_path: str = os.path.join(
        data_transformation_dir, LABEL_ENCODER_GENDER_FILE_NAME
    )
    onehot_encoder_geo_path: str = os.path.join(
        data_transformation_dir, ONEHOT_ENCODER_GEO_FILE_NAME
    )
    scaler_path: str = os.path.join(data_transformation_dir, SCALER_FILE_NAME)
    transformed_train_path: str = os.path.join(
        data_transformation_dir, TRANSFORMED_TRAIN_FILE_NAME
    )
    transformed_test_path: str = os.path.join(
        data_transformation_dir, TRANSFORMED_TEST_FILE_NAME
    )


@dataclass
class ModelTrainerConfig:
    model_trainer_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, MODEL_TRAINER_DIR
    )
    trained_model_path: str = os.path.join(model_trainer_dir, MODEL_FILE_NAME)
    hidden_layer_1_neurons: int = HIDDEN_LAYER_1_NEURONS
    hidden_layer_2_neurons: int = HIDDEN_LAYER_2_NEURONS
    learning_rate: float = LEARNING_RATE
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    early_stopping_patience: int = EARLY_STOPPING_PATIENCE
    validation_split: float = VALIDATION_SPLIT
    tensorboard_log_dir: str = os.path.join(model_trainer_dir, "tensorboard_logs")


@dataclass
class HyperparameterTuningConfig:
    hp_tuning_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, HP_TUNING_DIR
    )
    best_params_path: str = os.path.join(hp_tuning_dir, BEST_PARAMS_FILE_NAME)
    neurons_grid: list = None
    layers_grid: list = None
    epochs_grid: list = None
    cv_folds: int = HP_CV_FOLDS

    def __post_init__(self):
        self.neurons_grid = HP_GRID_NEURONS
        self.layers_grid = HP_GRID_LAYERS
        self.epochs_grid = HP_GRID_EPOCHS


@dataclass
class ModelEvaluationConfig:
    model_evaluation_dir: str = os.path.join(
        training_pipeline_config.artifact_dir, MODEL_EVALUATION_DIR
    )
    metrics_file_path: str = os.path.join(model_evaluation_dir, METRICS_FILE_NAME)
    classification_threshold: float = CLASSIFICATION_THRESHOLD
    acceptable_accuracy_score: float = ACCEPTABLE_ACCURACY_SCORE
