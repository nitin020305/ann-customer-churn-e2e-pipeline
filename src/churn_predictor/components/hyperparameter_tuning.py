import sys

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from sklearn.model_selection import GridSearchCV

try:
    from scikeras.wrappers import KerasClassifier
except ImportError:  # pragma: no cover
    KerasClassifier = None

from src.churn_predictor.entity.config_entity import HyperparameterTuningConfig
from src.churn_predictor.entity.artifact_entity import (
    DataTransformationArtifact,
    HyperparameterTuningArtifact,
)
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger
from src.churn_predictor.utils.main_utils import load_numpy_array, write_yaml_file

logger = get_logger(__name__)


def create_model(neurons: int = 32, layers: int = 1, input_dim: int = None) -> Sequential:
    """Factory function used by KerasClassifier to build a model for a given param combo."""
    model = Sequential()
    model.add(Dense(neurons, activation="relu", input_shape=(input_dim,)))

    for _ in range(layers - 1):
        model.add(Dense(neurons, activation="relu"))

    model.add(Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


class HyperparameterTuner:
    """
    Runs GridSearchCV over the ANN's neuron count, layer count, and epoch count
    to find the best-performing configuration before final training.
    """

    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        hyperparameter_tuning_config: HyperparameterTuningConfig,
    ):
        try:
            if KerasClassifier is None:
                raise ImportError(
                    "scikeras is required for hyperparameter tuning. "
                    "Install it with `pip install scikeras`."
                )
            self.data_transformation_artifact = data_transformation_artifact
            self.hyperparameter_tuning_config = hyperparameter_tuning_config
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def initiate_hyperparameter_tuning(self) -> HyperparameterTuningArtifact:
        try:
            logger.info("Starting hyperparameter tuning (GridSearchCV)")

            train_arr = load_numpy_array(
                self.data_transformation_artifact.transformed_train_path
            )
            X_train, y_train = train_arr[:, :-1], train_arr[:, -1]

            keras_model = KerasClassifier(
                model=lambda neurons, layers: create_model(
                    neurons=neurons, layers=layers, input_dim=X_train.shape[1]
                ),
                neurons=32,
                layers=1,
                verbose=1,
            )

            param_grid = {
                "neurons": self.hyperparameter_tuning_config.neurons_grid,
                "layers": self.hyperparameter_tuning_config.layers_grid,
                "epochs": self.hyperparameter_tuning_config.epochs_grid,
            }

            grid = GridSearchCV(
                estimator=keras_model,
                param_grid=param_grid,
                n_jobs=-1,
                cv=self.hyperparameter_tuning_config.cv_folds,
                verbose=1,
            )
            grid_result = grid.fit(X_train, y_train)

            best_params = grid_result.best_params_
            best_score = float(grid_result.best_score_)

            logger.info(f"Best params: {best_params} | Best CV score: {best_score:.4f}")

            write_yaml_file(
                file_path=self.hyperparameter_tuning_config.best_params_path,
                content={"best_params": best_params, "best_score": best_score},
                replace=True,
            )

            return HyperparameterTuningArtifact(
                best_params=best_params,
                best_score=best_score,
                best_params_path=self.hyperparameter_tuning_config.best_params_path,
            )
        except Exception as e:
            raise ChurnPredictorException(e, sys)
