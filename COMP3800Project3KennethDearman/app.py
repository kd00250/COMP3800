import pickle
import pandas as pd
import math

from flask import Flask, request, jsonify, render_template

flask_app = Flask(__name__)

# Load the saved model and encoder
RF_model = pickle.load(open("model.pkl", "rb"))
encoder = pickle.load(open("encoder.pkl", "rb"))


@flask_app.route("/")
def index():
    return render_template("index.html")


@flask_app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json() if request.is_json else request.form

        carat = float(data["carat"])
        cut = data["cut"]
        color = data["color"]
        clarity = data["clarity"]
        depth = float(data["depth"])
        table = float(data["table"])
        x = float(data["x"])
        y = float(data["y"])
        z = float(data["z"])

        numeric_values = [carat, depth, table, x, y, z]

        if not all(math.isfinite(v) and v > 0
                   for v in numeric_values):
            raise ValueError("Measurements must be positive numbers.")

        features = pd.DataFrame({
            "carat": [carat],
            "cut": [cut],
            "color": [color],
            "clarity": [clarity],
            "depth": [depth],
            "table": [table],
            "x": [x],
            "y": [y],
            "z": [z]
        })

        categorical_columns = ["cut", "color", "clarity"]

        features[categorical_columns] = encoder.transform(
            features[categorical_columns]
        )

        features = features[RF_model.feature_names_in_]

        result = RF_model.predict(features)
        predicted_price = float(result[0])

        if request.is_json:
            return jsonify({
                "predicted_price": predicted_price
            })

        return render_template(
            "index.html",
            predicted_text=f"${predicted_price:,.2f}"
        )

    except (ValueError, KeyError, TypeError) as error:

        if request.is_json:
            return jsonify({"error": str(error)}), 400

        return render_template(
            "index.html",
            error_text=str(error)
        ), 400


if __name__ == "__main__":
    flask_app.run(debug=True)