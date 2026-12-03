"""Chat-style Streamlit front-end for the document Q&A model.

To run:
    streamlit run aiTools-App2.py
"""

import streamlit as st

from aiTools import (
    DEFAULT_THRESHOLD,
    MODEL_NAME,
    answer_question,
    format_reply,
    load_qa_model,
    load_sample_document,
)


@st.cache_resource(show_spinner="Downloading / loading the model (first run only)...")
def get_model():
    # Cached so the model is loaded once, not on every Streamlit rerun.
    return load_qa_model()


st.set_page_config(page_title="Document Q&A Bot", page_icon="📄")
st.title("📄 Document Q&A Bot")
st.caption(f"Hugging Face model: `{MODEL_NAME}` · runs locally · no API key")

with st.sidebar:
    st.header("1. Choose a document")
    uploaded = st.file_uploader("Upload a .txt file", type=["txt"])
    default_text = (
        uploaded.read().decode("utf-8", errors="ignore") if uploaded else load_sample_document()
    )
    context = st.text_area("…or edit / paste text here", default_text, height=300)

    st.header("2. Settings")
    threshold = st.slider(
        "Minimum confidence to show an answer",
        0.0, 1.0, DEFAULT_THRESHOLD, 0.05,
        help="Higher = fewer answers, but fewer wrong guesses.",
    )
    if st.button("Clear chat"):
        st.session_state.messages = []

    st.info(
        "This model **extracts** answers from the document; it does not "
        "invent new text. Always check the quoted evidence."
    )

# messages is a list of dictionaries, each containing the role
# (user or assistant) and the content of the message
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Ask a question about the document...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not context.strip():
            reply = "Please upload or paste a document in the sidebar first."
        else:
            qa = get_model()
            with st.spinner("Searching the document..."):  # inform user that answer is being generated
                res = answer_question(qa, question, context, threshold)
            reply = format_reply(res)
        st.markdown(reply)

    st.session_state.messages.append({"role": "assistant", "content": reply})
