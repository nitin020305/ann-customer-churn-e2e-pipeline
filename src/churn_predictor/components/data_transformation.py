import sys

import pandas as pd

from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder

from src.churn_predictor.constants import (
    TARGET_COLUMN,
    DROP_COLUMNS,
    CATEGORICAL_COLUMNS_LABEL,
    CATEGORICAL_COLUMNS_ONEHOT,
)
from src.churn_predictor.entity.config_entity import DataTransformationConfig
from src.churn_predictor.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
)
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger
from src.churn_predictor.utils.main_utils import (
    read_csv_data,
    save_object,
    save_numpy_array,
)

logger = get_logger(__name__)


class DataTransformation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_transformation_config: DataTransformationConfig,
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_transformation_config = data_transformation_config
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    @staticmethod
    def _drop_irrelevant_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
        columns_to_drop = [c for c in DROP_COLUMNS if c in dataframe.columns]
        return dataframe.drop(columns=columns_to_drop)

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            logger.info("Starting data transformation")

            train_df = read_csv_data(self.data_ingestion_artifact.train_file_path)
            test_df = read_csv_data(self.data_ingestion_artifact.test_file_path)

            train_df = self._drop_irrelevant_columns(train_df)
            test_df = self._drop_irrelevant_columns(test_df)

            # ---- Label encode Gender (fit on train only, apply to both) ----
            label_encoder_gender = LabelEncoder()
            train_df["Gender"] = label_encoder_gender.fit_transform(train_df["Gender"])
            test_df["Gender"] = label_encoder_gender.transform(test_df["Gender"])

            # ---- One-hot encode Geography (fit on train only, apply to both) ----
            onehot_encoder_geo = OneHotEncoder(handle_unknown="ignore")
            geo_train_encoded = onehot_encoder_geo.fit_transform(
                train_df[["Geography"]]
            ).toarray()
            geo_test_encoded = onehot_encoder_geo.transform(
                test_df[["Geography"]]
            ).toarray()

            geo_cols = onehot_encoder_geo.get_feature_names_out(["Geography"])

            geo_train_df = pd.DataFrame(
                geo_train_encoded, columns=geo_cols, index=train_df.index
            )
            geo_test_df = pd.DataFrame(
                geo_test_encoded, columns=geo_cols, index=test_df.index
            )

            train_df = pd.concat(
                [train_df.drop("Geography", axis=1), geo_train_df], axis=1
            )
            test_df = pd.concat(
                [test_df.drop("Geography", axis=1), geo_test_df], axis=1
            )

            # ---- Split features/target ----
            X_train = train_df.drop(TARGET_COLUMN, axis=1)
            y_train = train_df[TARGET_COLUMN]
            X_test = test_df.drop(TARGET_COLUMN, axis=1)
            y_test = test_df[TARGET_COLUMN]

            # ---- Scale (fit on train only) ----
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # ---- Persist encoders/scaler ----
            save_object(self.data_transformation_config.label_encoder_gender_path, label_encoder_gender)
            save_object(self.data_transformation_config.onehot_encoder_geo_path, onehot_encoder_geo)
            save_object(self.data_transformation_config.scaler_path, scaler)

            # ---- Persist transformed arrays (features + target as last column) ----
            train_arr = pd.concat(
                [pd.DataFrame(X_train_scaled), y_train.reset_index(drop=True)], axis=1
            ).to_numpy()
            test_arr = pd.concat(
                [pd.DataFrame(X_test_scaled), y_test.reset_index(drop=True)], axis=1
            ).to_numpy()

            save_numpy_array(self.data_transformation_config.transformed_train_path, train_arr)
            save_numpy_array(self.data_transformation_config.transformed_test_path, test_arr)

            logger.info("Data transformation completed successfully")

            return DataTransformationArtifact(
                label_encoder_gender_path=self.data_transformation_config.label_encoder_gender_path,
                onehot_encoder_geo_path=self.data_transformation_config.onehot_encoder_geo_path,
                scaler_path=self.data_transformation_config.scaler_path,
                transformed_train_path=self.data_transformation_config.transformed_train_path,
                transformed_test_path=self.data_transformation_config.transformed_test_path,
            )
        except Exception as e:
            raise ChurnPredictorException(e, sys)
