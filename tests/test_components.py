import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.churn_predictor.components.data_validation import DataValidation
from src.churn_predictor.utils.main_utils import save_object, load_object, save_numpy_array, load_numpy_array


SAMPLE_COLUMNS = [
    "RowNumber", "CustomerId", "Surname", "CreditScore", "Geography",
    "Gender", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
    "IsActiveMember", "EstimatedSalary", "Exited",
]


def _sample_dataframe(n=10):
    return pd.DataFrame({
        "RowNumber": range(1, n + 1),
        "CustomerId": range(1000, 1000 + n),
        "Surname": ["Test"] * n,
        "CreditScore": np.random.randint(300, 850, n),
        "Geography": np.random.choice(["France", "Spain", "Germany"], n),
        "Gender": np.random.choice(["Male", "Female"], n),
        "Age": np.random.randint(18, 70, n),
        "Tenure": np.random.randint(0, 10, n),
        "Balance": np.random.uniform(0, 200000, n),
        "NumOfProducts": np.random.randint(1, 4, n),
        "HasCrCard": np.random.randint(0, 2, n),
        "IsActiveMember": np.random.randint(0, 2, n),
        "EstimatedSalary": np.random.uniform(10000, 150000, n),
        "Exited": np.random.randint(0, 2, n),
    })


class TestDataValidation:
    def test_validate_number_of_columns_true(self):
        df = _sample_dataframe()
        assert DataValidation.validate_number_of_columns(df) is True

    def test_validate_number_of_columns_false(self):
        df = _sample_dataframe().drop(columns=["Surname"])
        assert DataValidation.validate_number_of_columns(df) is False

    def test_validate_required_columns_true(self):
        df = _sample_dataframe()
        assert DataValidation.validate_required_columns(df) is True

    def test_validate_required_columns_false(self):
        df = _sample_dataframe().drop(columns=["Exited"])
        assert DataValidation.validate_required_columns(df) is False


class TestMainUtils:
    def test_save_and_load_object(self, tmp_path):
        obj = {"a": 1, "b": 2}
        file_path = str(tmp_path / "obj.pkl")
        save_object(file_path, obj)
        loaded = load_object(file_path)
        assert loaded == obj

    def test_save_and_load_numpy_array(self, tmp_path):
        arr = np.array([[1, 2, 3], [4, 5, 6]])
        file_path = str(tmp_path / "arr.npy")
        save_numpy_array(file_path, arr)
        loaded = load_numpy_array(file_path)
        assert np.array_equal(arr, loaded)

    def test_load_object_missing_file_raises(self, tmp_path):
        with pytest.raises(Exception):
            load_object(str(tmp_path / "does_not_exist.pkl"))
