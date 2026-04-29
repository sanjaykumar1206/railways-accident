from flask import Flask, request, jsonify
from flask_cors import CORS
from predict import predict_cluster
from count_from_dataset import get_dataset_counts

app = Flask(__name__)

# ✅ Allow React (Vite runs on port 5173 by default)
CORS(app, origins=["http://localhost:5173", "http://127.0.0.1:5173"])


# ===============================
# DATASET COUNTS
# ===============================
@app.route("/dataset-counts", methods=["GET"])
def dataset_counts():
    try:
        counts = get_dataset_counts()
        return jsonify(counts)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ===============================
# PREDICT (Now accepts JSON)
# ===============================
@app.route("/predict", methods=["POST"])
def predict():

    # ✅ Accept JSON from React
    if request.is_json:
        data = request.get_json()
        text = data.get("text", "")
    else:
        # Optional: fallback for form-data
        text = request.form.get("text", "")

    if not text.strip():
        return jsonify({"error": "No input given"}), 400

    try:
        result = predict_cluster(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ===============================
# HEALTH CHECK
# ===============================
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "Backend running successfully"})


# ===============================
# RUN
# ===============================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)