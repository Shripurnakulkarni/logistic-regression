
import pickle

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

with open("model.pkl", "rb") as file:
    bundle = pickle.load(file)
model = bundle["model"]

FIELDS = [('mean radius', 'Mean radius', 14), ('mean texture', 'Mean texture', 19), ('mean smoothness', 'Mean smoothness', 0.096), ('mean concavity', 'Mean concavity', 0.09)]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None

    if request.method == "POST":
        try:
            row = {name: float(request.form[name]) for name, label, example in FIELDS}
            if any(not 0 <= value <= 10000 for value in row.values()):
                raise ValueError
            prediction = model.predict(pd.DataFrame([row]))[0]
            result = ["Malignant", "Benign"][int(prediction)]
        except ValueError:
            error = "Enter a number from 0 to 10000 in every box."

    return render_template("index.html", fields=FIELDS, result=result,
                           error=error, metric=bundle["metric"])


if __name__ == "__main__":
    app.run()
