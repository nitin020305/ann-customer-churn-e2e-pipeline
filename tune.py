"""
Entry point to run hyperparameter tuning (GridSearchCV) on the ANN
architecture (neurons, layers, epochs) before final training.

Usage:
    python tune.py
"""
import sys

from src.churn_predictor.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    HyperparameterTuningConfig,
)
from src.churn_predictor.components.data_ingestion import DataIngestion
from src.churn_predictor.components.data_transformation import DataTransformation
from src.churn_predictor.components.hyperparameter_tuning import HyperparameterTuner
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger

logger = get_logger(__name__)

if __name__ == "__main__":
    try:
        data_ingestion = DataIngestion(data_ingestion_config=DataIngestionConfig())
        data_ingestion_artifact = data_ingestion.initiate_data_ingestion()

        data_transformation = DataTransformation(
            data_ingestion_artifact=data_ingestion_artifact,
            data_transformation_config=DataTransformationConfig(),
        )
        data_transformation_artifact = data_transformation.initiate_data_transformation()

        tuner = HyperparameterTuner(
            data_transformation_artifact=data_transformation_artifact,
            hyperparameter_tuning_config=HyperparameterTuningConfig(),
        )
        tuning_artifact = tuner.initiate_hyperparameter_tuning()

        print("\nHyperparameter tuning complete.")
        print(f"Best params: {tuning_artifact.best_params}")
        print(f"Best CV score: {tuning_artifact.best_score:.4f}")
        print(f"Saved to: {tuning_artifact.best_params_path}")
    except Exception as e:
        logger.error(f"Hyperparameter tuning failed: {e}")
        raise ChurnPredictorException(e, sys)
