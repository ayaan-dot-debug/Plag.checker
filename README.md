# Plagiarism Checker Chatbot (Flask)

A simple plagiarism checker chatbot built with Flask. It uses TF-IDF + cosine similarity (with optional HuggingFace sentence embeddings) to compare user text against a local SQLite database and a few online sources. It highlights sentences with high similarity and returns an overall similarity percentage.

## Features
- Chatbot-style UI with Tailwind CSS
- Paste text or upload `.txt`, `.docx`, `.pdf`
- Compare against:
  - Locally stored documents (SQLite)
  - A few online sources (DuckDuckGo + requests + BeautifulSoup)
- Highlight highly similar sentences (> 80%) in red
- Optional semantic similarity using `sentence-transformers`
- Modular services for future upgrades

## Quickstart

### 1) Create and activate a virtual environment (Windows PowerShell)
```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies
```powershell
pip install -r requirements.txt
```

If you don't want HuggingFace model downloads, you can skip `sentence-transformers` by removing it from `requirements.txt` and the checkbox will fall back to TF-IDF.

### 3) Run the app
```powershell
python app.py
```
Open `http://localhost:5000` in your browser.

## How it works
- `services/db.py`: Initializes SQLite DB, seeds sample docs, and provides helpers to add/fetch documents.
- `services/nlp.py`: Splits text into sentences, computes similarity (TF-IDF by default; optional Sentence Transformers), flags sentences over 80% similarity, and computes overall similarity.
- `services/scrape.py`: Uses DuckDuckGo HTML results to fetch a few web pages and extracts paragraph text for comparison.
- `services/extract.py`: Extracts text from uploaded `.txt`, `.docx`, and `.pdf` files.
- `templates/index.html`: Tailwind-based chatbot UI.

## Notes
- Web results are best-effort and may vary by network/location. For production, consider using a stable web search API.
- Sentence highlighting is simple and conservative. You can adjust the threshold inside `services/nlp.py` (`red_threshold`).
- The app seeds a couple of demo documents at startup.

## Future upgrades
- Persist user submissions optionally or with consent
- Add Turnitin/Grammarly APIs behind `services/` adapters
- Add authentication & user history
- Improve PDF extraction using `pypdfium2` or `pdfminer.six`

## License
MIT


