from flask import Flask, render_template, request
import pickle
import numpy as np
from newspaper import Article
import requests

app = Flask(__name__)

# Load trained model + embedder
model = pickle.load(open("model.pkl", "rb"))
embedder = pickle.load(open("embedder.pkl", "rb"))

# Store history
history = []

# 🔥 PUT YOUR NEWS API KEY HERE
NEWS_API_KEY = "8b22c3c471664b5987469b026123a085"


@app.route("/", methods=["GET", "POST"])
def home():

    global history

    # ---------- DEFAULT VALUES (PREVENTS ALL ERRORS) ----------
    prediction = None
    confidence = 0
    confidence_level = ""
    risk_level = ""
    explanation = ""
    warning = ""
    user_text = ""
    keywords = []

    real_count = 0
    fake_count = 0
    total = 0
    avg_conf = 0
    system_status = ""

    # ---------- FETCH LIVE NEWS ----------
    try:
        url_api = f"https://newsapi.org/v2/top-headlines?country=in&apiKey={NEWS_API_KEY}"
        response = requests.get(url_api).json()
        articles = response.get("articles", [])[:5]
    except:
        articles = []

    # ---------- HANDLE FORM ----------
    if request.method == "POST":

        user_text = request.form.get("news")
        url = request.form.get("url")

        # URL extraction
        if url and url.strip() != "":
            try:
                article = Article(url)
                article.download()
                article.parse()
                user_text = article.text
            except:
                user_text = ""

        # Empty input check
        if not user_text or user_text.strip() == "":
            return render_template(
                "index.html",
                prediction=None,
                confidence=0,
                confidence_level="",
                risk_level="",
                explanation="",
                warning="",
                user_text="",
                keywords=[],
                total=0,
                real_count=0,
                fake_count=0,
                history=[],
                avg_conf=0,
                system_status="",
                articles=articles
            )

        # ---------- ML PREDICTION ----------
        embedding = embedder.encode([user_text])

        pred = model.predict(embedding)[0]
        prob = model.predict_proba(embedding)[0]

        confidence = round(float(np.max(prob)) * 100, 2)
        prediction = pred

        # ---------- CONFIDENCE LEVEL ----------
        if confidence >= 80:
            confidence_level = "High Confidence"
        elif confidence >= 60:
            confidence_level = "Moderate Confidence"
        else:
            confidence_level = "Low Confidence"

        # ---------- RISK ----------
        risk_level = "Low Risk" if prediction == "Real" else "High Risk ⚠️"

        # ---------- EXPLANATION ----------
        if prediction == "Fake":
            explanation = "Semantic patterns indicate possible misinformation."
        else:
            explanation = "Content aligns with legitimate news patterns."

        # ---------- WARNING ----------
        if confidence < 60:
            warning = "⚠️ Model has low confidence. Verify from trusted sources."

        # ---------- KEYWORDS ----------
        keywords = user_text.split()[:5]

        # ---------- SAVE HISTORY ----------
        history.append({
            "prediction": prediction,
            "confidence": confidence
        })

        # ---------- STATS ----------
        real_count = sum(1 for i in history if i["prediction"] == "Real")
        fake_count = sum(1 for i in history if i["prediction"] == "Fake")
        total = len(history)

        # ---------- INSIGHTS ----------
        if total > 0:
            avg_conf = round(sum(x["confidence"] for x in history) / total, 2)

            if avg_conf > 80:
                system_status = "High Reliability"
            elif avg_conf > 60:
                system_status = "Moderate Reliability"
            else:
                system_status = "Low Reliability"

        # ---------- RETURN RESULT ----------
        return render_template(
            "index.html",
            prediction=prediction,
            confidence=confidence,
            confidence_level=confidence_level,
            risk_level=risk_level,
            explanation=explanation,
            warning=warning,
            user_text=user_text,
            keywords=keywords,
            total=total,
            real_count=real_count,
            fake_count=fake_count,
            history=history,
            avg_conf=avg_conf,
            system_status=system_status,
            articles=articles
        )

    # ---------- FIRST LOAD ----------
    return render_template(
        "index.html",
        prediction=None,
        confidence=0,
        confidence_level="",
        risk_level="",
        explanation="",
        warning="",
        user_text="",
        keywords=[],
        total=0,
        real_count=0,
        fake_count=0,
        history=[],
        avg_conf=0,
        system_status="",
        articles=articles
    )


if __name__ == "__main__":
    app.run(debug=True)