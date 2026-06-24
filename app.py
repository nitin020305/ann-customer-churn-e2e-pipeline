from flask import Flask, render_template, request

from src.churn_predictor.pipeline.prediction_pipeline import (
    ChurnData,
    PredictionPipeline,
)
from src.churn_predictor.exception import ChurnPredictorException
from src.churn_predictor.logger import get_logger

logger = get_logger(__name__)

app = Flask(__name__)

# Loaded once at startup; finds the latest trained artifacts automatically.
prediction_pipeline = PredictionPipeline()


@app.route("/")
def home():
    return render_template(
        "index.html",
        geographies=prediction_pipeline.get_geographies(),
        genders=prediction_pipeline.get_genders(),
    )


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.form

        churn_data = ChurnData(
            credit_score=int(data["credit_score"]),
            geography=data["geography"],
            gender=data["gender"],
            age=int(data["age"]),
            tenure=int(data["tenure"]),
            balance=float(data["balance"]),
            num_of_products=int(data["num_of_products"]),
            has_cr_card=int(data.get("has_cr_card","0")),
            is_active_member=int(data.get("is_active_member","0")),
            estimated_salary=float(data["estimated_salary"]),
        )

        prob = prediction_pipeline.predict(churn_data)
        result = "Likely to churn" if prob > 0.5 else "Not likely to churn"

        return render_template(
            "index.html",
            prediction_text=f"Churn Probability: {prob:.2f} → {result}",
            geographies=prediction_pipeline.get_geographies(),
            genders=prediction_pipeline.get_genders(),
        )

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
