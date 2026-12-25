import json
import re
from pathlib import Path

import streamlit as st
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------- Configuration -----------------------------
st.set_page_config(
    page_title="Ask AI — FAQ Chatbot",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
FAQ_FILE = BASE_DIR / "faqs.json"
MATCH_THRESHOLD = 0.16

stemmer = PorterStemmer()
STOP_WORDS = set(ENGLISH_STOP_WORDS)

# ----------------------------- Styling -----------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {font-family: 'DM Sans', sans-serif;}
    .stApp {
        background:
            radial-gradient(circle at 6% 0%, rgba(83,109,254,.11), transparent 27%),
            radial-gradient(circle at 100% 12%, rgba(28,184,174,.09), transparent 24%),
            #f5f7fc;
    }
    .block-container {max-width: 850px; padding-top: 2rem; padding-bottom: 3rem;}
    #MainMenu, footer {visibility: hidden;}

    .hero {text-align:center; padding: .4rem 0 1.5rem;}
    .hero-pill {
        display:inline-block; padding:.38rem .8rem; border-radius:999px;
        background:#eef1ff; border:1px solid #dfe5ff; color:#465bd2;
        font-size:.76rem; font-weight:800; letter-spacing:.05em;
    }
    .hero h1 {
        color:#172033; font-size:clamp(2.1rem,5vw,3rem); line-height:1.1;
        letter-spacing:-.05em; margin:.8rem 0 .5rem; font-weight:800;
    }
    .hero p {color:#65728a; max-width:580px; margin:0 auto; font-size:1rem;}

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background:rgba(255,255,255,.94); border:1px solid #e6eaf3;
        border-radius:18px; box-shadow:0 12px 32px rgba(30,47,90,.05);
    }
    [data-testid="stChatMessage"] {
        border:1px solid #e8ecf4; border-radius:16px;
        background:rgba(255,255,255,.85); padding:.85rem 1rem;
    }
    [data-testid="stChatInput"] {
        border-color:#dfe5f0; border-radius:15px;
    }
    div.stButton > button {
        border-radius:11px; border:1px solid #dfe4f1;
        min-height:2.5rem; font-weight:700;
    }
    div.stButton > button[kind="primary"] {
        background:linear-gradient(135deg,#536dfe,#4057e8);
        border:0; color:#fff;
    }
    .muted {color:#7c879b; font-size:.82rem;}
    .small-heading {font-size:.8rem; font-weight:800; color:#56627a;
        letter-spacing:.08em; text-transform:uppercase;}
    .footer-note {text-align:center; color:#8a94a6; font-size:.78rem; margin-top:1.2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------- NLP preprocessing -----------------------------
def preprocess_text(text: str) -> str:
    """
    Clean and normalize text:
    1. Convert to lowercase.
    2. Tokenize with NLTK.
    3. Keep alphabetic tokens and remove English stop words.
    4. Apply Porter stemming.
    """
    tokens = wordpunct_tokenize(text.lower())
    cleaned_tokens = []

    for token in tokens:
        if not re.fullmatch(r"[a-z]+", token):
            continue
        if token in STOP_WORDS:
            continue
        if len(token) <= 1:
            continue
        cleaned_tokens.append(stemmer.stem(token))

    return " ".join(cleaned_tokens)


@st.cache_data
def load_faqs():
    """Load FAQ questions and answers from the local JSON knowledge base."""
    if not FAQ_FILE.exists():
        raise FileNotFoundError(
            "faqs.json was not found. Keep it in the same folder as app.py."
        )

    with FAQ_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list) or not data:
        raise ValueError("faqs.json must contain a non-empty list of FAQs.")

    required_fields = {"question", "answer"}
    for index, item in enumerate(data):
        if not isinstance(item, dict) or not required_fields.issubset(item):
            raise ValueError(f"FAQ item {index + 1} must include question and answer.")

    return data


@st.cache_resource
def build_search_index(faq_json_text: str):
    """
    Create TF-IDF vectors from each FAQ's question, alternate examples, and keywords.
    faq_json_text is the cache key so editing the JSON rebuilds the index.
    """
    faq_list = json.loads(faq_json_text)
    documents = []

    for faq in faq_list:
        searchable_parts = [
            faq.get("question", ""),
            " ".join(faq.get("keywords", [])),
            " ".join(faq.get("examples", [])),
        ]
        documents.append(" ".join(searchable_parts))

    vectorizer = TfidfVectorizer(
        preprocessor=preprocess_text,
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(documents)
    return vectorizer, matrix


def find_best_faq(user_question: str, faq_list, vectorizer, faq_matrix):
    """Find the FAQ with the highest cosine similarity to the user's question."""
    query_vector = vectorizer.transform([user_question])
    scores = cosine_similarity(query_vector, faq_matrix).flatten()

    if scores.size == 0:
        return None, 0.0

    best_index = int(scores.argmax())
    best_score = float(scores[best_index])

    if best_score < MATCH_THRESHOLD:
        return None, best_score

    return faq_list[best_index], best_score


def get_bot_response(user_question: str, faq_list, vectorizer, faq_matrix):
    """Handle greetings, common conversational phrases, and FAQ retrieval."""
    normalized = user_question.lower().strip()
    simple_text = re.sub(r"[^a-z\s]", "", normalized)
    simple_text = " ".join(simple_text.split())

    if simple_text in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}:
        return (
            "Hello! 👋 I'm Ask AI, an FAQ chatbot about Artificial Intelligence and "
            "Machine Learning. Ask me a question, or choose one of the suggested topics below.",
            None,
            None,
        )

    if simple_text in {"thanks", "thank you", "thanks a lot"}:
        return ("You're welcome! Ask another AI or Machine Learning question anytime.", None, None)

    if simple_text in {"bye", "goodbye", "see you"}:
        return ("Goodbye! Thanks for using Ask AI. 👋", None, None)

    matched_faq, score = find_best_faq(user_question, faq_list, vectorizer, faq_matrix)

    if matched_faq is None:
        return (
            "I couldn't find a close match in my current FAQ knowledge base. "
            "Try rephrasing your question or ask about AI, Machine Learning, neural networks, "
            "NLP, model training, or evaluation metrics.",
            None,
            score,
        )

    return (matched_faq["answer"], matched_faq["question"], score)


# ----------------------------- Load the knowledge base -----------------------------
try:
    faqs = load_faqs()
    faq_json_text = json.dumps(faqs, ensure_ascii=False, sort_keys=True)
    vectorizer, faq_matrix = build_search_index(faq_json_text)
except (OSError, ValueError, json.JSONDecodeError) as error:
    st.error(f"Could not load the FAQ knowledge base: {error}")
    st.stop()


# ----------------------------- Main interface -----------------------------
st.markdown(
    """
    <div class="hero">
      <span class="hero-pill">CODEALPHA · ARTIFICIAL INTELLIGENCE</span>
      <h1>Ask AI</h1>
      <p>Your simple FAQ assistant for Artificial Intelligence and Machine Learning.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.container(border=True):
    col1, col2 = st.columns([4, 1], vertical_alignment="center")
    with col1:
        st.markdown("**AI & Machine Learning Help Desk**")
        st.markdown(
            '<span class="muted">Ask a question below. I will search the FAQ knowledge base for the closest answer.</span>',
            unsafe_allow_html=True,
        )
    with col2:
        if st.button("Clear chat", use_container_width=True):
            st.session_state["messages"] = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! 👋 I'm Ask AI. Ask me anything about Artificial Intelligence "
                    "or Machine Learning. You can also try one of the suggested questions."
                ),
                "matched_question": None,
                "score": None,
            }
        ]

    st.divider()

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message["role"] == "assistant" and message.get("matched_question"):
                st.caption(f"Matched FAQ: {message['matched_question']}")

            if message["role"] == "assistant" and message.get("score") is not None:
                st.caption(
                    f"Cosine similarity: {message['score']:.2f} "
                    "(similarity score, not a probability)"
                )

    prompt = st.chat_input("Type your AI or Machine Learning question…")

    if prompt:
        st.session_state["messages"].append(
            {"role": "user", "content": prompt, "matched_question": None, "score": None}
        )

        answer, matched_question, score = get_bot_response(
            prompt, faqs, vectorizer, faq_matrix
        )

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": answer,
                "matched_question": matched_question,
                "score": score,
            }
        )
        st.rerun()


# ----------------------------- Suggested questions -----------------------------
st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
st.markdown('<div class="small-heading">Try asking</div>', unsafe_allow_html=True)

suggestions = [
    "What is Artificial Intelligence?",
    "Difference between AI and Machine Learning?",
    "Explain supervised learning",
    "What is a neural network?",
    "What is overfitting?",
    "What is NLP?",
]

rows = [suggestions[:3], suggestions[3:]]
for row_index, row in enumerate(rows):
    cols = st.columns(3)
    for col, question in zip(cols, row):
        with col:
            if st.button(question, key=f"suggestion_{row_index}_{question}", use_container_width=True):
                st.session_state["messages"].append(
                    {"role": "user", "content": question, "matched_question": None, "score": None}
                )
                answer, matched_question, score = get_bot_response(
                    question, faqs, vectorizer, faq_matrix
                )
                st.session_state["messages"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "matched_question": matched_question,
                        "score": score,
                    }
                )
                st.rerun()


with st.expander("About this chatbot"):
    st.write(
        f"This chatbot currently contains **{len(faqs)} FAQs** about AI and Machine Learning."
    )
    st.write(
        "It cleans and tokenizes text with NLTK, removes common English stop words, "
        "applies Porter stemming, converts FAQ text into TF-IDF vectors, and uses cosine "
        "similarity to retrieve the closest answer."
    )
    st.write(
        "This is a retrieval-based FAQ chatbot. It selects answers from its local FAQ file; "
        "it does not generate new answers like a large language model."
    )

st.markdown(
    '<div class="footer-note">Built with Python, Streamlit, NLTK and scikit-learn · '
    'Answers come from the included local FAQ knowledge base.</div>',
    unsafe_allow_html=True,
)
