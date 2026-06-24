import os
import sys
import datetime

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping, TensorBoard

from src.churn_predictor.entity.config_entity import ModelTrainerConfig
from src.churn_predictor.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger
from src.churn_predictor.utils.main_utils import load_numpy_array

logger = get_logger(__name__)


class ModelTrainer:
    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ):
        try:
            self.data_transformation_artifact = data_transformation_artifact
            self.model_trainer_config = model_trainer_config
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def build_model(self, input_dim: int) -> Sequential:
        """Builds the ANN architecture: 2 hidden layers + sigmoid output."""
        try:
            model = Sequential(
                [
                    Dense(
                        self.model_trainer_config.hidden_layer_1_neurons,
                        activation="relu",
                        input_shape=(input_dim,),
                    ),
                    Dense(
                        self.model_trainer_config.hidden_layer_2_neurons,
                        activation="relu",
                    ),
                    Dense(1, activation="sigmoid"),
                ]
            )

            optimizer = tf.keras.optimizers.Adam(
                learning_rate=self.model_trainer_config.learning_rate
            )
            model.compile(
                optimizer=optimizer,
                loss="binary_crossentropy",
                metrics=["accuracy"],
            )
            return model
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def initiate_model_training(self) -> ModelTrainerArtifact:
        try:
            logger.info("Starting model training")

            train_arr = load_numpy_array(
                self.data_transformation_artifact.transformed_train_path
            )
            test_arr = load_numpy_array(
                self.data_transformation_artifact.transformed_test_path
            )

            X_train, y_train = train_arr[:, :-1], train_arr[:, -1]
            X_test, y_test = test_arr[:, :-1], test_arr[:, -1]

            model = self.build_model(input_dim=X_train.shape[1])
            model.summary()

            log_dir = os.path.join(
                self.model_trainer_config.tensorboard_log_dir,
                datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
            )
            tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
            early_stopping_callback = EarlyStopping(
                monitor="val_loss",
                patience=self.model_trainer_config.early_stopping_patience,
                restore_best_weights=True,
            )

            history = model.fit(
                X_train,
                y_train,
                validation_data=(X_test, y_test),
                epochs=self.model_trainer_config.epochs,
                batch_size=self.model_trainer_config.batch_size,
                callbacks=[tensorboard_callback, early_stopping_callback],
                verbose=1,
            )

            os.makedirs(
                os.path.dirname(self.model_trainer_config.trained_model_path),
                exist_ok=True,
            )
            model.save(self.model_trainer_config.trained_model_path)
            logger.info(
                f"Saved trained model to {self.model_trainer_config.trained_model_path}"
            )

            train_accuracy = float(history.history["accuracy"][-1])
            val_accuracy = float(history.history["val_accuracy"][-1])

            return ModelTrainerArtifact(
                trained_model_path=self.model_trainer_config.trained_model_path,
                train_accuracy=train_accuracy,
                val_accuracy=val_accuracy,
            )
        except Exception as e:
            raise ChurnPredictorException(e, sys)
