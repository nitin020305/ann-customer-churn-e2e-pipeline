from dataclasses import dataclass


@dataclass
class DataIngestionArtifact:
    train_file_path: str
    test_file_path: str


@dataclass
class DataValidationArtifact:
    validation_status: bool
    validation_report_file_path: str


@dataclass
class DataTransformationArtifact:
    label_encoder_gender_path: str
    onehot_encoder_geo_path: str
    scaler_path: str
    transformed_train_path: str
    transformed_test_path: str


@dataclass
class ModelTrainerArtifact:
    trained_model_path: str
    train_accuracy: float
    val_accuracy: float


@dataclass
class HyperparameterTuningArtifact:
    best_params: dict
    best_score: float
    best_params_path: str


@dataclass
class ClassificationMetricArtifact:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float


@dataclass
class ModelEvaluationArtifact:
    is_model_accepted: bool
    metrics: ClassificationMetricArtifact
    metrics_file_path: str
