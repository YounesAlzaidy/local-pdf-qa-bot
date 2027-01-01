# Local PDF QA Bot

An extractive question-answering interface for selectable-text PDFs. Upload a document and ask a question to receive an answer with its page and source excerpt.

## How it works

The app splits PDF text into chunks, fits TF-IDF vectors to the document, retrieves passages from an ephemeral Chroma index, then uses a local QA transformer to select an answer span. The index is rebuilt for each question. It is not a generative chatbot.

## Setup

Python 3.12, dependencies in requirements.txt, and a local Hugging Face-compatible extractive QA model directory are required. For example: distilbert/distilbert-base-cased-distilled-squad. Model files are not included; obtain them separately and review their license.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:QA_MODEL = "C:\path\to\local\model"
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:7860. The bundled example is fictional; ask when the library closes on weekdays. The app binds to localhost. Gradio may keep uploaded files temporarily.

## Limitations

Image-only PDFs need OCR. Retrieval and confidence are heuristic: inspect the source. Tables, complex layouts and cross-page questions may reduce accuracy. The model and dependencies have their own licenses.

## Tests

Run `python -m unittest -v` after setting QA_MODEL. Without it, the end-to-end model test is skipped. Four tests passed locally with the example PDF and a cached model; this is a smoke test, not a benchmark.
