# WeatherGPT — Flask + RAG + Gemini LLM

This project adds a real backend to the WeatherGPT website:
- **Weather API:** live conditions and 5-day forecast from Open-Meteo.
- **RAG:** retrieves relevant weather guidance from `knowledge_base/weather_knowledge.json` using TF-IDF similarity.
- **LLM:** sends the user question, live weather JSON, and retrieved documents to Gemini.
- **Fallback:** if no Gemini key is configured or the LLM request fails, the app returns a clearly labelled retrieval-based fallback.

## Run locally

1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Create a virtual environment (recommended):
   - Windows: `py -m venv .venv` then `.venv\\Scripts\\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Set your Gemini key in the terminal:
   - Windows PowerShell: `$env:GEMINI_API_KEY="YOUR_KEY_HERE"`
   - macOS/Linux: `export GEMINI_API_KEY="YOUR_KEY_HERE"`
6. Start the website: `python app.py`
7. Open `http://127.0.0.1:5000`.

Get a Gemini API key from Google AI Studio. Never put the key in the HTML/JavaScript frontend or publish it in a public repository.

## Test

Open `http://127.0.0.1:5000/api/health` to see whether the LLM is configured and how many knowledge documents are indexed.

Ask questions such as:
- Will it rain today?
- What should I know about thunderstorms?
- Is it too hot for outdoor activities?
- How should I plan a trip with this forecast?

## How RAG works here

The knowledge JSON is indexed at startup. The app retrieves up to three relevant passages for each question. These passages are combined with live Open-Meteo data in the Gemini prompt. The answer returns with the retrieved document titles in `sources`.

This is a compact educational RAG implementation using TF-IDF, not a production vector database. You can later swap in embeddings and ChromaDB. The included knowledge documents are general guidance, not official warnings. Always consult official local weather/emergency services for critical decisions.
