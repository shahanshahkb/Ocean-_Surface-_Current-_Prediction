from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model (directly, no dictionary)
model = joblib.load("model/rf_ocean_current_model.pkl")

# Features must match your training order
features = [
    'ssh', 'ssh_anom', 'latitude', 'longitude',
    'dssh_dy', 'dssh_dx', 'coriolis',
    'u_geo', 'v_geo', 'sin_time', 'cos_time'
]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Read values from form
    input_values = [float(request.form[f]) for f in features]

    # Convert to 2D array for prediction
    input_array = np.array([input_values])

    # Predict
    prediction = model.predict(input_array)

    u_current = prediction[0][0]
    v_current = prediction[0][1]

    result = f"Predicted Ocean Current → U: {u_current:.4f}, V: {v_current:.4f}"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)