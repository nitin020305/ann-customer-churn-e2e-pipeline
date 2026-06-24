import sys

import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.churn_predictor.entity.config_entity import ModelEvaluationConfig
from src.churn_predictor.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
    ModelEvaluationArtifact,
    ClassificationMetricArtifact,
)
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger
from src.churn_predictor.utils.main_utils import load_numpy_array, write_yaml_file

logger = get_logger(__name__)


class ModelEvaluation:
    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
        model_evaluation_config: ModelEvaluationConfig,
    ):
        try:
            self.data_transformation_artifact = data_transformation_artifact
            self.model_trainer_artifact = model_trainer_artifact
            self.model_evaluation_config = model_evaluation_config
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        try:
            logger.info("Starting model evaluation")

            test_arr = load_numpy_array(
                self.data_transformation_artifact.transformed_test_path
            )
            X_test, y_test = test_arr[:, :-1], test_arr[:, -1]

            model = tf.keras.models.load_model(
                self.model_trainer_artifact.trained_model_path
            )

            y_pred_prob = model.predict(X_test)
            threshold = self.model_evaluation_config.classification_threshold
            y_pred = (y_pred_prob > threshold).astype(int)

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred_prob)

            metrics = ClassificationMetricArtifact(
                accuracy=float(accuracy),
                precision=float(precision),
                recall=float(recall),
                f1_score=float(f1),
                roc_auc=float(roc_auc),
            )

            write_yaml_file(
                file_path=self.model_evaluation_config.metrics_file_path,
                content=metrics.__dict__,
                replace=True,
            )

            is_model_accepted = (
                accuracy >= self.model_evaluation_config.acceptable_accuracy_score
            )

            logger.info(
                f"Evaluation metrics: {metrics} | Model accepted: {is_model_accepted}"
            )

            return ModelEvaluationArtifact(
                is_model_accepted=is_model_accepted,
                metrics=metrics,
                metrics_file_path=self.model_evaluation_config.metrics_file_path,
            )
        except Exception as e:
            raise ChurnPredictorException(e, sys)
