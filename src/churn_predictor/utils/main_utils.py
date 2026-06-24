import os
import sys
import pickle

import yaml
import numpy as np
import pandas as pd

from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger

logger = get_logger(__name__)


def read_csv_data(file_path: str) -> pd.DataFrame:
    """Reads a CSV file into a pandas DataFrame."""
    try:
        logger.info(f"Reading CSV data from: {file_path}")
        return pd.read_csv(file_path)
    except Exception as e:
        raise ChurnPredictorException(e, sys)


def save_object(file_path: str, obj) -> None:
    """Serializes any python object (encoder, scaler, etc.) via pickle."""
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
        logger.info(f"Saved object to: {file_path}")
    except Exception as e:
        raise ChurnPredictorException(e, sys)


def load_object(file_path: str):
    """Loads a pickled python object from disk."""
    try:
        if not os.path.exists(file_path):
            raise Exception(f"File path: {file_path} does not exist")

        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        raise ChurnPredictorException(e, sys)


def save_numpy_array(file_path: str, array: np.ndarray) -> None:
    """Saves a numpy array to disk in .npy format."""
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        with open(file_path, "wb") as file_obj:
            np.save(file_obj, array)
        logger.info(f"Saved numpy array to: {file_path}")
    except Exception as e:
        raise ChurnPredictorException(e, sys)


def load_numpy_array(file_path: str) -> np.ndarray:
    """Loads a numpy array from a .npy file."""
    try:
        with open(file_path, "rb") as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise ChurnPredictorException(e, sys)


def write_yaml_file(file_path: str, content: dict, replace: bool = False) -> None:
    """Writes a dictionary to a YAML file."""
    try:
        if replace and os.path.exists(file_path):
            os.remove(file_path)

        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, "w") as file:
            yaml.dump(content, file)
        logger.info(f"Wrote YAML file to: {file_path}")
    except Exception as e:
        raise ChurnPredictorException(e, sys)


def read_yaml_file(file_path: str) -> dict:
    """Reads a YAML file and returns its contents as a dictionary."""
    try:
        with open(file_path, "rb") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise ChurnPredictorException(e, sys)
