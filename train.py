"""
Entry point to run the full training pipeline:
data ingestion -> data validation -> data transformation -> model training -> model evaluation

Usage:
    python train.py
"""
import sys

from src.churn_predictor.pipeline.training_pipeline import TrainingPipeline
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger

logger = get_logger(__name__)

if __name__ == "__main__":
    try:
        pipeline = TrainingPipeline()
        artifact = pipeline.run_pipeline()
        print("\nTraining complete.")
        print(f"Model accepted: {artifact.is_model_accepted}")
        print(f"Metrics: {artifact.metrics}")
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        raise ChurnPredictorException(e, sys)
