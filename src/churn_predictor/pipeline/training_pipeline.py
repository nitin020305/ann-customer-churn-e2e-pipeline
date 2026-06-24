import sys

from src.churn_predictor.entity.config_entity import (
    TrainingPipelineConfig,
    DataIngestionConfig,
    DataValidationConfig,
    DataTransformationConfig,
    ModelTrainerConfig,
    ModelEvaluationConfig,
)
from src.churn_predictor.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
    ModelEvaluationArtifact,
)
from src.churn_predictor.components.data_ingestion import DataIngestion
from src.churn_predictor.components.data_validation import DataValidation
from src.churn_predictor.components.data_transformation import DataTransformation
from src.churn_predictor.components.model_trainer import ModelTrainer
from src.churn_predictor.components.model_evaluation import ModelEvaluation
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    def __init__(self, source_file_path: str = None):
        self.training_pipeline_config = TrainingPipelineConfig()
        self.source_file_path = source_file_path

    def start_data_ingestion(self) -> DataIngestionArtifact:
        try:
            data_ingestion_config = DataIngestionConfig()
            data_ingestion = DataIngestion(
                data_ingestion_config=data_ingestion_config,
                source_file_path=self.source_file_path,
            )
            return data_ingestion.initiate_data_ingestion()
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def start_data_validation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataValidationArtifact:
        try:
            data_validation_config = DataValidationConfig()
            data_validation = DataValidation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_config=data_validation_config,
            )
            return data_validation.initiate_data_validation()
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def start_data_transformation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataTransformationArtifact:
        try:
            data_transformation_config = DataTransformationConfig()
            data_transformation = DataTransformation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_transformation_config=data_transformation_config,
            )
            return data_transformation.initiate_data_transformation()
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def start_model_training(
        self, data_transformation_artifact: DataTransformationArtifact
    ) -> ModelTrainerArtifact:
        try:
            model_trainer_config = ModelTrainerConfig()
            model_trainer = ModelTrainer(
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_config=model_trainer_config,
            )
            return model_trainer.initiate_model_training()
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def start_model_evaluation(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ) -> ModelEvaluationArtifact:
        try:
            model_evaluation_config = ModelEvaluationConfig()
            model_evaluation = ModelEvaluation(
                data_transformation_artifact=data_transformation_artifact,
                model_trainer_artifact=model_trainer_artifact,
                model_evaluation_config=model_evaluation_config,
            )
            return model_evaluation.initiate_model_evaluation()
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def run_pipeline(self) -> ModelEvaluationArtifact:
        try:
            logger.info("========== TRAINING PIPELINE STARTED ==========")

            data_ingestion_artifact = self.start_data_ingestion()
            data_validation_artifact = self.start_data_validation(
                data_ingestion_artifact
            )

            if not data_validation_artifact.validation_status:
                raise Exception(
                    "Data validation failed. Check the validation report for details."
                )

            data_transformation_artifact = self.start_data_transformation(
                data_ingestion_artifact
            )
            model_trainer_artifact = self.start_model_training(
                data_transformation_artifact
            )
            model_evaluation_artifact = self.start_model_evaluation(
                data_transformation_artifact, model_trainer_artifact
            )

            logger.info("========== TRAINING PIPELINE COMPLETED ==========")
            logger.info(f"Final evaluation artifact: {model_evaluation_artifact}")

            return model_evaluation_artifact
        except Exception as e:
            raise ChurnPredictorException(e, sys)


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run_pipeline()
