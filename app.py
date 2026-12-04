import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request
from sklearn.feature_extraction.text import TfidfVectorizer

app = Flask(__name__)

MODEL_FILE = "ANN.pki"
VECTORIZER_FILE = "vectorizer.pkl"
EXPECTED_FEATURES = 10  # Matches InputLayer batch_shape: [null, 10] in ANN.pki


def load_ann_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file '{path}' was not found in {os.getcwd()}.")
    with open(path, "rb") as f:
        return pickle.load(f)


def get_feature_extractor(vec_path: str):
    """Loads a saved vectorizer if available, otherwise fits a fallback 10-feature TF-IDF."""
    if os.path.exists(vec_path):
        with open(vec_path, "rb") as f:
            return pickle.load(f), True

    sample_corpus = [
        "amazing product great quality love it fast delivery",
        "awesome experience works perfectly very happy",
        "good value for money nice design recommended",
        "excellent service super helpful friendly team",
        "terrible product waste of money broken on arrival",
        "awful experience very slow poor quality disappointed",
        "bad support rude staff would not buy again",
        "horrible defect stopped working after one day",
        "average item okay for the price nothing special",
        "decent packaging arrived on time standard quality",
    ]
    fallback_vec = TfidfVectorizer(max_features=EXPECTED_FEATURES)
    fallback_vec.fit(sample_corpus)
    return fallback_vec, False


model = None
model_error = None
try:
    model = load_ann_model(MODEL_FILE)
except Exception as exc:
    model_error = str(exc)

vectorizer, using_saved_vectorizer = get_feature_extractor(VECTORIZER_FILE)


def text_to_ten_features(text: str, vec) -> np.ndarray:
    """Transforms text into a (1, 10) float32 array matching ANN.pki input shape."""
    features = vec.transform([text])
    dense = features.toarray() if hasattr(features, "toarray") else np.asarray(features)
    dense = np.asarray(dense, dtype=np.float32)

    if dense.ndim == 1:
        dense = dense.reshape(1, -1)

    # Pad with zeros or truncate if feature count differs from 10
    if dense.shape[1] < EXPECTED_FEATURES:
        pad_width = EXPECTED_FEATURES - dense.shape[1]
        dense = np.pad(dense, ((0, 0), (0, pad_width)), mode="constant")
    elif dense.shape[1] > EXPECTED_FEATURES:
        dense = dense[:, :EXPECTED_FEATURES]

    return dense


def predict_review(review_text: str):
    if model is None:
        raise RuntimeError(model_error or "ANN model is not loaded.")

    x_input = text_to_ten_features(review_text, vectorizer)
    raw_pred = model.predict(x_input, verbose=0)
    prob = float(np.ravel(raw_pred)[0])
    prob = min(max(prob, 0.0), 1.0)

    if prob >= 0.5:
        sentiment = "Positive"
        confidence_pct = prob * 100.0
    else:
        sentiment = "Negative"
        confidence_pct = (1.0 - prob) * 100.0

    return {
        "sentiment": sentiment,
        "positive_score_pct": round(prob * 100.0, 2),
        "confidence_pct": round(confidence_pct, 2),
    }


HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>ANN Sentiment Analyzer</title>
    <style>
        :root {
            --bg-start: #0f172a;
            --bg-end: #1e293b;
            --card-bg: #ffffff;
            --text-main: #0f172a;
            --text-muted: #64748b;
            --primary: #4f46e5;
            --primary-hover: #4338ca;
            --pos-bg: #dcfce7;
            --pos-text: #166534;
            --pos-bar: #16a34a;
            --neg-bg: #fee2e2;
            --neg-text: #991b1b;
            --neg-bar: #dc2626;
            --border: #e2e8f0;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
        }

        body {
            min-height: 100vh;
            background: linear-gradient(135deg, var(--bg-start) 0%, var(--bg-end) 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 24px;
            color: var(--text-main);
        }

        .wrapper {
            width: 100%;
            max-width: 680px;
            background: var(--card-bg);
            border-radius: 20px;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.35);
            overflow: hidden;
        }

        .hero {
            background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 100%);
            color: #ffffff;
            padding: 28px 32px;
        }

        .hero-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            background: rgba(255, 255, 255, 0.18);
            padding: 5px 10px;
            border-radius: 999px;
            margin-bottom: 10px;
        }

        .hero h1 {
            font-size: 1.7rem;
            font-weight: 700;
            margin-bottom: 6px;
        }

        .hero p {
            font-size: 0.95rem;
            color: rgba(255, 255, 255, 0.9);
        }

        .content {
            padding: 30px 32px;
        }

        label {
            display: block;
            font-weight: 600;
            font-size: 0.95rem;
            margin-bottom: 8px;
        }

        textarea {
            width: 100%;
            min-height: 135px;
            padding: 14px 16px;
            border: 1.5px solid var(--border);
            border-radius: 12px;
            font-size: 1rem;
            line-height: 1.5;
            resize: vertical;
            transition: border-color 0.2s, box-shadow 0.2s;
        }

        textarea:focus {
            outline: none;
            border-color: var(--primary);
            box-shadow: 0 0 0 4px rgba(79, 70, 229, 0.15);
        }

        .btn-submit {
            margin-top: 16px;
            width: 100%;
            padding: 14px 20px;
            border: none;
            border-radius: 12px;
            background: var(--primary);
            color: #ffffff;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.2s, transform 0.08s;
        }

        .btn-submit:hover {
            background: var(--primary-hover);
        }

        .btn-submit:active {
            transform: scale(0.99);
        }

        .notice {
            margin-top: 16px;
            padding: 12px 14px;
            border-radius: 10px;
            font-size: 0.88rem;
            background: #fffbeb;
            color: #92400e;
            border: 1px solid #fde68a;
        }

        .error-box {
            margin-top: 16px;
            padding: 12px 14px;
            border-radius: 10px;
            font-size: 0.9rem;
            background: #fef2f2;
            color: #991b1b;
            border: 1px solid #fecaca;
        }

        .result-card {
            margin-top: 24px;
            padding: 22px;
            border-radius: 16px;
            background: #f8fafc;
            border: 1px solid var(--border);
        }

        .result-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
            margin-bottom: 16px;
        }

        .sentiment-pill {
            padding: 7px 16px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 1rem;
        }

        .pill-positive {
            background: var(--pos-bg);
            color: var(--pos-text);
        }

        .pill-negative {
            background: var(--neg-bg);
            color: var(--neg-text);
        }

        .score-readout {
            text-align: right;
        }

        .score-main {
            font-size: 1.65rem;
            font-weight: 800;
            color: var(--text-main);
        }

        .score-sub {
            font-size: 0.82rem;
            color: var(--text-muted);
        }

        .progress-track {
            width: 100%;
            height: 12px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
        }

        .progress-fill-positive {
            height: 100%;
            background: var(--pos-bar);
            border-radius: 999px;
        }

        .progress-fill-negative {
            height: 100%;
            background: var(--neg-bar);
            border-radius: 999px;
        }

        .footer-meta {
            margin-top: 14px;
            font-size: 0.82rem;
            color: var(--text-muted);
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
        }
    </style>
</head>
<body>
    <div class="wrapper">
        <div class="hero">
            <span class="hero-badge">ANN.pki • Keras Sequential</span>
            <h1>Review Sentiment &amp; Score Analyzer</h1>
            <p>Enter any customer review below to classify sentiment and view its score.</p>
        </div>

        <div class="content">
            {% if not using_saved_vectorizer %}
                <div class="notice">
                    <strong>Note:</strong> No <code>vectorizer.pkl</code> was found alongside <code>ANN.pki</code>.
                    A fallback 10-feature TF-IDF transformer is active—add your trained <code>vectorizer.pkl</code> for best accuracy.
                </div>
            {% endif %}

            <form method="POST">
                <label for="review">Customer Review</label>
                <textarea
                    id="review"
                    name="review"
                    placeholder="Type or paste a review here, e.g., 'The product works smoothly and exceeded my expectations!'"
                >{{ review_text }}</textarea>
                <button type="submit" class="btn-submit">Analyze Sentiment</button>
            </form>

            {% if error_msg %}
                <div class="error-box">{{ error_msg }}</div>
            {% endif %}

            {% if result %}
                {% set is_pos = (result.sentiment == "Positive") %}
                <div class="result-card">
                    <div class="result-header">
                        <span class="sentiment-pill {{ 'pill-positive' if is_pos else 'pill-negative' }}">
                            {{ "😊 Positive" if is_pos else "😞 Negative" }}
                        </span>
                        <div class="score-readout">
                            <div class="score-main">{{ result.confidence_pct }}%</div>
                            <div class="score-sub">Confidence Score</div>
                        </div>
                    </div>

                    <div class="progress-track">
                        <div
                            class="{{ 'progress-fill-positive' if is_pos else 'progress-fill-negative' }}"
                            style="width: {{ result.confidence_pct }}%;"
                        ></div>
                    </div>

                    <div class="footer-meta">
                        <span>Sigmoid Output (Positive Score): <strong>{{ result.positive_score_pct }}%</strong></span>
                        <span>Input Shape: <strong>(1, 10)</strong></span>
                    </div>
                </div>
            {% endif %}
        </div>
    </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    review_text = ""
    result = None
    error_msg = None

    if request.method == "POST":
        review_text = request.form.get("review", "").strip()
        if not review_text:
            error_msg = "Please enter a review before clicking Analyze Sentiment."
        else:
            try:
                result = predict_review(review_text)
            except Exception as exc:
                error_msg = f"Prediction error: {exc}"

    return render_template_string(
        HTML_PAGE,
        review_text=review_text,
        result=result,
        error_msg=error_msg,
        using_saved_vectorizer=using_saved_vectorizer,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
