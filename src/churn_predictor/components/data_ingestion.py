import os
import sys
import shutil

from sklearn.model_selection import train_test_split

from src.churn_predictor.constants import DATA_FILE_NAME
from src.churn_predictor.entity.config_entity import DataIngestionConfig
from src.churn_predictor.entity.artifact_entity import DataIngestionArtifact
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger
from src.churn_predictor.utils.main_utils import read_csv_data

logger = get_logger(__name__)


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig, source_file_path: str = None):
        """
        :param data_ingestion_config: configuration for data ingestion paths/params
        :param source_file_path: path to the original Churn_Modelling.csv.
            Defaults to <project_root>/notebooks/data/Churn_Modelling.csv
        """
        try:
            self.data_ingestion_config = data_ingestion_config
            self.source_file_path = source_file_path or os.path.join(
                "notebooks", "data", DATA_FILE_NAME
            )
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def export_raw_data(self):
        """Copies the raw source CSV into the artifact directory for traceability."""
        try:
            os.makedirs(
                os.path.dirname(self.data_ingestion_config.raw_data_path), exist_ok=True
            )
            shutil.copy(self.source_file_path, self.data_ingestion_config.raw_data_path)
            logger.info(
                f"Copied raw data from {self.source_file_path} to "
                f"{self.data_ingestion_config.raw_data_path}"
            )
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def split_data_as_train_test(self) -> DataIngestionArtifact:
        """Reads the raw CSV, splits into train/test sets and persists them."""
        try:
            dataframe = read_csv_data(self.source_file_path)
            logger.info(f"Loaded raw dataset with shape: {dataframe.shape}")

            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.test_size,
                random_state=self.data_ingestion_config.random_state,
            )

            os.makedirs(
                os.path.dirname(self.data_ingestion_config.train_file_path), exist_ok=True
            )

            train_set.to_csv(self.data_ingestion_config.train_file_path, index=False)
            test_set.to_csv(self.data_ingestion_config.test_file_path, index=False)

            logger.info(
                f"Exported train ({train_set.shape}) and test ({test_set.shape}) sets"
            )

            return DataIngestionArtifact(
                train_file_path=self.data_ingestion_config.train_file_path,
                test_file_path=self.data_ingestion_config.test_file_path,
            )
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            logger.info("Starting data ingestion")
            self.export_raw_data()
            artifact = self.split_data_as_train_test()
            logger.info(f"Data ingestion completed: {artifact}")
            return artifact
        except Exception as e:
            raise ChurnPredictorException(e, sys)
