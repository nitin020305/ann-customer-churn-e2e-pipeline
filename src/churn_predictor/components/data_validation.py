import sys

import pandas as pd

from src.churn_predictor.constants import TARGET_COLUMN, DROP_COLUMNS
from src.churn_predictor.entity.config_entity import DataValidationConfig
from src.churn_predictor.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
)
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger
from src.churn_predictor.utils.main_utils import read_csv_data, write_yaml_file

logger = get_logger(__name__)

EXPECTED_COLUMNS = [
    "RowNumber", "CustomerId", "Surname", "CreditScore", "Geography",
    "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary", "Exited",
]


class DataValidation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    @staticmethod
    def validate_number_of_columns(dataframe: pd.DataFrame) -> bool:
        return len(dataframe.columns) == len(EXPECTED_COLUMNS)

    @staticmethod
    def validate_required_columns(dataframe: pd.DataFrame) -> bool:
        missing_columns = [
            col for col in EXPECTED_COLUMNS if col not in dataframe.columns
        ]
        if missing_columns:
            logger.info(f"Missing columns: {missing_columns}")
            return False
        return True

    @staticmethod
    def check_target_column_balance(dataframe: pd.DataFrame) -> dict:
        return dataframe[TARGET_COLUMN].value_counts(normalize=True).to_dict()

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            logger.info("Starting data validation")
            train_df = read_csv_data(self.data_ingestion_artifact.train_file_path)
            test_df = read_csv_data(self.data_ingestion_artifact.test_file_path)

            validation_status = True
            report = {}

            for name, df in [("train", train_df), ("test", test_df)]:
                cols_ok = self.validate_number_of_columns(df)
                req_cols_ok = self.validate_required_columns(df)
                null_counts = df.isnull().sum().to_dict()
                has_nulls = any(v > 0 for v in null_counts.values())

                report[name] = {
                    "column_count_match": cols_ok,
                    "required_columns_present": req_cols_ok,
                    "null_counts": null_counts,
                    "has_nulls": has_nulls,
                    "target_balance": self.check_target_column_balance(df),
                }

                if not (cols_ok and req_cols_ok):
                    validation_status = False

            write_yaml_file(
                file_path=self.data_validation_config.validation_report_file_path,
                content=report,
                replace=True,
            )

            logger.info(f"Data validation status: {validation_status}")

            return DataValidationArtifact(
                validation_status=validation_status,
                validation_report_file_path=self.data_validation_config.validation_report_file_path,
            )
        except Exception as e:
            raise ChurnPredictorException(e, sys)
