# CodeAlpha FAQ Chatbot

A retrieval-based FAQ chatbot built with **Python, Streamlit, NLTK, and scikit-learn** for CodeAlpha's Artificial Intelligence Internship — Task 2.

The chatbot answers questions about **Artificial Intelligence and Machine Learning** by searching a local FAQ knowledge base. It preprocesses text, builds TF-IDF vectors, and uses cosine similarity to find the closest matching FAQ.

## Features

- Clean chat-style interface.
- Preloaded FAQ knowledge base with 40 AI and Machine Learning questions.
- Text cleaning and tokenization using NLTK.
- Lowercase normalization, stop-word removal, and Porter stemming.
- TF-IDF text vectorization.
- Cosine similarity-based FAQ matching.
- Confidence threshold and fallback message for questions without a close match.
- Suggested questions for quick testing.
- Recent chat remains visible during the session.
- Clear-chat control.
- FAQ content stored separately in `faqs.json`, so questions and answers can be edited without changing the chatbot logic.

## Technology used

- **Python** — application logic.
- **Streamlit** — chat user interface.
- **NLTK** — tokenization and Porter stemming.
- **scikit-learn** — TF-IDF vectorization and cosine similarity.

## Project structure

```text
CodeAlpha_FAQChatbot/
├── app.py
├── faqs.json
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
└── .streamlit/
    └── config.toml
```

## How it works

1. The chatbot loads questions, answers, keywords, and example phrasings from `faqs.json`.
2. The text preprocessor converts text to lowercase, tokenizes it with NLTK, removes common English stop words, and applies Porter stemming.
3. `TfidfVectorizer` converts the FAQ text into numerical vectors.
4. When a user submits a question, the chatbot preprocesses and vectorizes it using the same vocabulary.
5. Cosine similarity compares the user's question with each FAQ vector.
6. The chatbot returns the answer for the best match when the similarity score is above the configured threshold.
7. If there is no sufficiently close match, the chatbot asks the user to rephrase or choose a supported topic.

**Note:** A cosine similarity score is a text-similarity measure, not a probability or a guarantee that the answer is correct.

## Run locally

### 1. Install Python

Use Python 3.9 or newer.

### 2. Open this project folder

Open it in VS Code, or open a terminal inside the project folder.

### 3. Create a virtual environment (recommended)

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the chatbot

```bash
streamlit run app.py
```

Streamlit will show a local URL in the terminal. Open it in your browser.

## Add or edit FAQs

Open `faqs.json`. Each FAQ has this structure:

```json
{
  "question": "What is Artificial Intelligence?",
  "answer": "Artificial Intelligence is a field of computer science...",
  "keywords": ["AI meaning", "intelligent machines"],
  "examples": ["Explain AI", "Define artificial intelligence"]
}
```

- `question`: the main question shown as the matched FAQ.
- `answer`: the chatbot's response.
- `keywords`: useful related terms for matching.
- `examples`: alternative ways a user may ask the question.

Keep the JSON valid when editing it. The app rebuilds its search index when the FAQ file content changes.

## Adjust matching strictness

In `app.py`, find:

```python
MATCH_THRESHOLD = 0.16
```

A higher threshold makes the chatbot more selective and may cause more fallback responses. A lower threshold accepts weaker text matches and may return less relevant answers. The best value depends on the FAQ content and how users phrase their questions.

## Deploy on Streamlit Community Cloud

1. Create a public GitHub repository named `CodeAlpha_FAQChatbot`.
2. Upload all project files and folders to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Select **Create app**.
5. Select your repository, branch, and `app.py` as the main file.
6. Deploy.

The platform will install the dependencies listed in `requirements.txt`.

## CodeAlpha Task 2 coverage

| Task 2 requirement | Implementation |
|---|---|
| Collect FAQs on a topic | `faqs.json` contains AI and ML FAQs |
| Preprocess text with an NLP library | NLTK tokenization, stop-word removal, and stemming |
| Match similar questions | TF-IDF vectors and cosine similarity |
| Display the best matching answer | Streamlit chat response with matched FAQ label |
| Optional chat UI | Streamlit chat interface |

---

**Internship:** CodeAlpha — Artificial Intelligence  
**Project:** Chatbot for FAQs
