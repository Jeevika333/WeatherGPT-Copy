import json
import os
from pathlib import Path

import requests
import mysql.connector
from flask import Flask, jsonify, render_template, request

from dotenv import load_dotenv

load_dotenv()

try:
    from google import genai
except ImportError:
    genai = None

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    TfidfVectorizer = None
    cosine_similarity = None

ROOT = Path(__file__).parent
app = Flask(__name__)

def get_db_connection():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", ""),
        database=os.getenv("MYSQL_DATABASE", "weathergpt"),
        connection_timeout=5
    )


def save_chat_history(city, question, answer):
    connection = None
    cursor = None

    try:
        connection = get_db_connection()
        cursor = connection.cursor()

        query = """
            INSERT INTO chat_history (city, question, answer)
            VALUES (%s, %s, %s)
        """

        cursor.execute(query, (city, question, answer))
        connection.commit()

        return True

    except mysql.connector.Error:
        app.logger.exception("MySQL saving failed")
        return False

    finally:
        if cursor is not None:
            cursor.close()

        if connection is not None and connection.is_connected():
            connection.close()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

with open(ROOT / "knowledge_base" / "weather_knowledge.json", encoding="utf-8") as f:
    DOCUMENTS = json.load(f)

# Build a small local retrieval index at startup. This is the RAG retrieval stage.
_texts = [f"{d['title']}. {d['text']}" for d in DOCUMENTS]
_vectorizer = None
_matrix = None
if TfidfVectorizer:
    _vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    _matrix = _vectorizer.fit_transform(_texts)

def retrieve(query, k=3):
    """Return the most relevant local knowledge documents for a user question."""
    if _vectorizer is None or _matrix is None:
        terms = set(query.lower().split())
        ranked = sorted(
            DOCUMENTS,
            key=lambda d: len(terms & set((d["title"] + " " + d["text"]).lower().split())),
            reverse=True,
        )
        return ranked[:k]
    qv = _vectorizer.transform([query])
    scores = cosine_similarity(qv, _matrix).ravel()
    indexes = scores.argsort()[::-1][:k]
    return [DOCUMENTS[i] for i in indexes if scores[i] > 0]

def get_weather(lat, lon):
    params = {
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
        "hourly": "precipitation_probability,temperature_2m,weather_code",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,sunrise,sunset",
        "timezone": "auto", "forecast_days": 5,
    }
    response = requests.get(WEATHER_URL, params=params, timeout=12)
    response.raise_for_status()
    return response.json()

def fallback_answer(message, weather, docs):
    """Transparent non-LLM fallback so the demo still answers without an API key."""
    current = weather.get("current", {})
    daily = weather.get("daily", {})
    context = " ".join(d["text"] for d in docs)
    temp = current.get("temperature_2m", "unknown")
    code = current.get("weather_code")
    rain = (daily.get("precipitation_probability_max") or [None])[0]
    question = message.lower()
    if any(x in question for x in ("rain", "umbrella", "precipitation")):
        direct = f"The forecast's maximum precipitation probability for today is {rain}%." if rain is not None else "Today's rain probability is unavailable."
    elif any(x in question for x in ("temperature", "hot", "cold", "wear", "clothes")):
        direct = f"The current temperature is {temp}°C."
    else:
        direct = f"The current temperature is {temp}°C, and today's maximum precipitation probability is {rain}%."
    return (direct + " " + context[:650] +
            "\n\nNote: Gemini is not configured, so this is a retrieval-based fallback answer, not an LLM-generated response.")

def generate_with_gemini(message, location, weather, docs):
    if not GEMINI_API_KEY or genai is None:
        return None
    client = genai.Client(api_key=GEMINI_API_KEY)
    context_docs = "\n\n".join(f"[{d['title']}]\n{d['text']}" for d in docs)
    # Ground the model in API data and retrieved knowledge; tell it not to invent values.
    prompt = f"""You are WeatherGPT, a careful conversational weather assistant.
Answer the user's question clearly and helpfully in plain language.
Use the supplied current weather and forecast data for weather facts, and the retrieved knowledge for general guidance.
Do not invent weather values or claim an official alert exists unless it appears in the data.
If data is missing, say so. For dangerous weather, recommend following official local advisories.
Cite knowledge source titles briefly in a 'Sources' line. Do not imply the retrieved documents are official forecasts.

User location: {location}
User question: {message}

LIVE WEATHER JSON:
{json.dumps(weather, ensure_ascii=False)}

RETRIEVED KNOWLEDGE (RAG):
{context_docs or "No matching knowledge documents were retrieved."}
"""
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return response.text.strip()

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "llm_configured": bool(GEMINI_API_KEY and genai is not None),
        "rag_documents": len(DOCUMENTS),
        "retriever": "TF-IDF cosine similarity" if _vectorizer is not None else "keyword fallback",
    })

@app.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    message = str(body.get("message", "")).strip()
    if not message:
        return jsonify({"error": "Please enter a question."}), 400
    location = str(body.get("location", "your location"))[:100]
    try:
        lat = float(body.get("latitude", 12.9716))
        lon = float(body.get("longitude", 77.5946))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Invalid coordinates")
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid location coordinates."}), 400
    try:
        weather = get_weather(lat, lon)
    except requests.RequestException:
        weather = {"error": "Live weather service is temporarily unavailable."}
    docs = retrieve(message, k=3)
    try:
        answer = generate_with_gemini(message, location, weather, docs)
        mode = "Gemini LLM + RAG" if answer else "RAG fallback (Gemini not configured)"
        if not answer:
            answer = fallback_answer(message, weather, docs)
    except Exception as exc:
        app.logger.exception("Gemini request failed")
        answer = fallback_answer(message, weather, docs)
        mode = "RAG fallback (LLM request failed)"
    
        # Save conversation in MySQL
        mysql_saved = save_chat_history(location, message, answer)

        return jsonify({
            "answer": answer,
            "sources": [d["title"] for d in docs],
            "mode": mode,
            "database_saved": mysql_saved
        })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=True)
