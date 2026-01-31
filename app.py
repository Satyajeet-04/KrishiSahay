import os
import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ================= LOAD DATA =================
# NOTE: Dataset is NOT committed to GitHub.
# Place kcc_dataset.csv in the same folder when running locally
DATA_FILE = "kcc_dataset.csv"

if not os.path.exists(DATA_FILE):
    st.error("Dataset file (kcc_dataset.csv) not found. Please download it from Kaggle.")
    st.stop()

data = pd.read_csv(DATA_FILE)
data = data[["question", "answer"]].dropna()
data["question"] = data["question"].str.lower()

# ================= TRAIN TF-IDF MODEL =================
@st.cache_resource
def train_model(questions):
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform(questions)
    return vectorizer, vectors

vectorizer, question_vectors = train_model(data["question"])

# ================= INIT HF SESSION =================
@st.cache_resource
def init_ai_session():
    session = requests.Session()
    headers = {"Content-Type": "application/json"}

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    session.headers.update(headers)
    return session

ai_session = init_ai_session()

# ================= STREAMLIT UI =================
st.set_page_config(page_title="KrishiSahay", layout="centered")
st.title("🌾 KrishiSahay – AI Agriculture Assistant")
st.caption("Powered by Kisan Call Centre data + AgriParam AI")

# Chat memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# ================= RETRIEVAL FUNCTION =================
def find_best_answer(query):
    query_vec = vectorizer.transform([query.lower()])
    scores = cosine_similarity(query_vec, question_vectors)
    best_idx = scores.argmax()
    best_score = scores[0][best_idx]

    if best_score > 0.15:
        return data.iloc[best_idx]["answer"]
    return None

# ================= AGRIPARAM AI =================
def ai_explain_agri(answer):
    url = "https://api-inference.huggingface.co/models/AgriParam/AgriParam-7B-Instruct"

    prompt = f"""
You are an agriculture expert assistant.
Explain the following advice in simple, farmer-friendly language.
Do NOT add new agricultural advice.

Advice:
{answer}
"""

    payload = {
        "inputs": prompt,
        "parameters": {
            "temperature": 0.3,
            "max_new_tokens": 200
        }
    }

    try:
        res = ai_session.post(url, json=payload, timeout=40)
        out = res.json()

        if isinstance(out, list) and "generated_text" in out[0]:
            return out[0]["generated_text"]

        if isinstance(out, dict) and "generated_text" in out:
            return out["generated_text"]

    except:
        pass

    return None

# ================= CHAT INPUT =================
user_input = st.chat_input("Ask your farming question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            kcc_answer = find_best_answer(user_input)

            if kcc_answer:
                response = f"**Official KCC Answer:**\n\n{kcc_answer}"

                ai_text = ai_explain_agri(kcc_answer)
                if ai_text:
                    response += f"\n\n🤖 **AgriParam AI Explanation:**\n\n{ai_text}"
                else:
                    response += "\n\n🤖 *AI explanation currently unavailable.*"
            else:
                response = (
                    "I could not find a close answer in the Kisan Call Centre database. "
                    "Please try rephrasing your question."
                )

            st.write(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

# ================= FOOTER =================
st.markdown("---")
st.caption(
    "⚠️ Answers are retrieved from historical Kisan Call Centre data. "
    "AgriParam AI is used only to explain verified answers."
)
