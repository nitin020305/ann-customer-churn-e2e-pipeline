import sys
import glob
import os

import pandas as pd
import tensorflow as tf

from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger
from src.churn_predictor.utils.main_utils import load_object

logger = get_logger(__name__)


def _find_latest_artifact(filename: str, artifacts_root: str = "artifacts") -> str:
    """
    Searches all timestamped artifact directories for the most recently
    modified file matching `filename`, e.g. model.h5 or scaler.pkl.
    """
    matches = glob.glob(os.path.join(artifacts_root, "**", filename), recursive=True)
    if not matches:
        raise FileNotFoundError(
            f"Could not locate '{filename}' under '{artifacts_root}'. "
            f"Have you run the training pipeline yet?"
        )
    return max(matches, key=os.path.getmtime)


class ChurnData:
    """Simple value object holding the raw inputs coming from the web form."""

    def __init__(
        self,
        credit_score: int,
        geography: str,
        gender: str,
        age: int,
        tenure: int,
        balance: float,
        num_of_products: int,
        has_cr_card: int,
        is_active_member: int,
        estimated_salary: float,
    ):
        self.credit_score = credit_score
        self.geography = geography
        self.gender = gender
        self.age = age
        self.tenure = tenure
        self.balance = balance
        self.num_of_products = num_of_products
        self.has_cr_card = has_cr_card
        self.is_active_member = is_active_member
        self.estimated_salary = estimated_salary

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "CreditScore": [self.credit_score],
                "Geography": [self.geography],
                "Gender": [self.gender],
                "Age": [self.age],
                "Tenure": [self.tenure],
                "Balance": [self.balance],
                "NumOfProducts": [self.num_of_products],
                "HasCrCard": [self.has_cr_card],
                "IsActiveMember": [self.is_active_member],
                "EstimatedSalary": [self.estimated_salary],
            }
        )


class PredictionPipeline:
    """
    Loads the trained model + preprocessing objects once, then exposes a
    `predict` method that takes raw form-style input and returns a churn
    probability. Used directly by the Flask app.
    """

    def __init__(self, artifacts_root: str = "artifacts"):
        try:
            self.model = tf.keras.models.load_model(
                _find_latest_artifact("model.h5", artifacts_root)
            )
            self.label_encoder_gender = load_object(
                _find_latest_artifact("label_encoder_gender.pkl", artifacts_root)
            )
            self.onehot_encoder_geo = load_object(
                _find_latest_artifact("onehot_encoder_geo.pkl", artifacts_root)
            )
            self.scaler = load_object(
                _find_latest_artifact("scaler.pkl", artifacts_root)
            )
            self.feature_columns = self.scaler.feature_names_in_
            logger.info("PredictionPipeline initialized with latest trained artifacts")
        except Exception as e:
            raise ChurnPredictorException(e, sys)

    def get_geographies(self):
        return list(self.onehot_encoder_geo.categories_[0])

    def get_genders(self):
        return list(self.label_encoder_gender.classes_)

    def predict(self, churn_data: ChurnData) -> float:
        """Returns the churn probability (0-1) for a single customer record."""
        try:
            input_df = churn_data.to_dataframe()

            input_df["Gender"] = self.label_encoder_gender.transform(
                input_df["Gender"]
            )

            geo_encoded = self.onehot_encoder_geo.transform(
                input_df[["Geography"]]
            ).toarray()
            geo_cols = self.onehot_encoder_geo.get_feature_names_out(["Geography"])
            geo_df = pd.DataFrame(geo_encoded, columns=geo_cols)

            input_df = pd.concat(
                [input_df.drop("Geography", axis=1), geo_df], axis=1
            )
            input_df = input_df.reindex(columns=self.feature_columns, fill_value=0)

            input_scaled = self.scaler.transform(input_df)
            prediction = self.model.predict(input_scaled)

            return float(prediction[0][0])
        except Exception as e:
            raise ChurnPredictorException(e, sys)
