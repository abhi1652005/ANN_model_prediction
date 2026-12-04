import os
import pickle
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer

st.set_page_config(
    page_title="ANN Sentiment & Score Analyzer",
    page_icon="💬",
    layout="centered",
)

MODEL_FILE = "ANN.pkl"
VECTORIZER_FILE = "vectorizer.pkl"
EXPECTED_FEATURES = 10  # Matches InputLayer batch_shape: [null, 10] in ANN.pki

st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        }
        .hero-box {
            background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 100%);
            color: #ffffff;
            padding: 24px 28px;
            border-radius: 18px 18px 0 0;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            background: rgba(255, 255, 255, 0.2);
            padding: 4px 10px;
            border-radius: 999px;
            margin-bottom: 8px;
        }
        .hero-box h1 {
            margin: 0;
            font-size: 1.65rem;
            color: #ffffff;
        }
        .hero-box p {
            margin: 6px 0 0;
            font-size: 0.94rem;
            color: rgba(255, 255, 255, 0.92);
        }
        .result-card {
            background: #ffffff;
            color: #0f172a;
            padding: 22px 24px;
            border-radius: 16px;
            margin-top: 18px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.14);
        }
        .result-top {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
            margin-bottom: 14px;
        }
        .pill-pos {
            background: #dcfce7;
            color: #166534;
            padding: 7px 16px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 1rem;
        }
        .pill-neg {
            background: #fee2e2;
            color: #991b1b;
            padding: 7px 16px;
            border-radius: 999px;
            font-weight: 700;
            font-size: 1rem;
        }
        .score-big {
            font-size: 1.6rem;
            font-weight: 800;
            color: #0f172a;
            line-height: 1.1;
        }
        .score-label {
            font-size: 0.8rem;
            color: #64748b;
            text-align: right;
        }
        .meta-row {
            margin-top: 10px;
            display: flex;
            justify-content: space-between;
            font-size: 0.85rem;
            color: #475569;
            flex-wrap: wrap;
            gap: 8px;
        }
    </style>
    <div class="hero-box">
        <span class="hero-badge">ANN.pki • Keras Sequential</span>
        <h1>Review Sentiment &amp; Score Analyzer</h1>
        <p>Enter any customer review below to classify sentiment and view its score.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_ann_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find '{path}' in {os.getcwd()}.")
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def get_feature_extractor(vec_path: str):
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


def text_to_ten_features(text: str, vec) -> np.ndarray:
    features = vec.transform([text])
    dense = features.toarray() if hasattr(features, "toarray") else np.asarray(features)
    dense = np.asarray(dense, dtype=np.float32)

    if dense.ndim == 1:
        dense = dense.reshape(1, -1)

    if dense.shape[1] < EXPECTED_FEATURES:
        dense = np.pad(dense, ((0, 0), (0, EXPECTED_FEATURES - dense.shape[1])), mode="constant")
    elif dense.shape[1] > EXPECTED_FEATURES:
        dense = dense[:, :EXPECTED_FEATURES]

    return dense


def predict_review(model, vec, review_text: str):
    x_input = text_to_ten_features(review_text, vec)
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


try:
    model = load_ann_model(MODEL_FILE)
except Exception as exc:
    st.error(f"Failed to load `{MODEL_FILE}`: {exc}")
    st.stop()

vectorizer, using_saved_vectorizer = get_feature_extractor(VECTORIZER_FILE)

if not using_saved_vectorizer:
    st.info(
        "No `vectorizer.pkl` found alongside `ANN.pki`—using a fallback 10-feature TF-IDF transformer. "
        "Add your trained `vectorizer.pkl` to the repo for exact training-time features."
    )

review_text = st.text_area(
    "Customer Review",
    height=130,
    placeholder="Type or paste a review here, e.g., 'The product works smoothly and exceeded my expectations!'",
)

if st.button("Analyze Sentiment", type="primary", use_container_width=True):
    cleaned = review_text.strip()
    if not cleaned:
        st.warning("Please enter a review before clicking **Analyze Sentiment**.")
    else:
        with st.spinner("Analyzing review..."):
            res = predict_review(model, vectorizer, cleaned)

        is_pos = res["sentiment"] == "Positive"
        pill_class = "pill-pos" if is_pos else "pill-neg"
        badge_text = "😊 Positive" if is_pos else "😞 Negative"

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-top">
                    <span class="{pill_class}">{badge_text}</span>
                    <div>
                        <div class="score-big">{res["confidence_pct"]}%</div>
                        <div class="score-label">Confidence Score</div>
                    </div>
                </div>
                <div class="meta-row">
                    <span>Sigmoid Output (Positive Score): <strong>{res["positive_score_pct"]}%</strong></span>
                    <span>Input Shape: <strong>(1, 10)</strong></span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(res["confidence_pct"] / 100.0, 0.0), 1.0))
