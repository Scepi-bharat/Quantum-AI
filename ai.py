from flask import Flask, render_template
import pandas as pd
from sklearn.ensemble import IsolationForest

app = Flask(__name__)

@app.route("/")
def home():
    # Load data
    data = pd.read_csv("transactions.csv")

    # Prepare data
    X = data[['amount']]

    # Train model
    model = IsolationForest(contamination=0.3)
    model.fit(X)

    # Predict
    data['fraud'] = model.predict(X)

    # Convert fraud column
    data['fraud'] = data['fraud'].map({1: "Normal", -1: "Fraud"})

    # Convert to list for HTML
    records = data.to_dict(orient="records")

    return render_template("index.html", records=records)

if __name__ == "__main__":
    app.run(debug=True)