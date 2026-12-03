"""Single-question Streamlit front-end for the document Q&A model.

To run:
    streamlit run aiTools-App.py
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
    # Created once and reused across reruns so the model isn't reloaded each click
    return load_qa_model()


st.set_page_config(page_title="Ask the Document", page_icon="🔎")
st.title("🔎 Ask the Document")
st.caption(f"Hugging Face model: `{MODEL_NAME}` · runs locally · no API key")

uploaded = st.file_uploader("Upload a .txt file (optional)", type=["txt"])
default_text = (
    uploaded.read().decode("utf-8", errors="ignore") if uploaded else load_sample_document()
)
context = st.text_area("Document", default_text, height=250)

question = st.text_input("Your question", "Who introduced the transformer architecture?")
threshold = st.slider("Minimum confidence to show an answer", 0.0, 1.0, DEFAULT_THRESHOLD, 0.05)

if st.button("Ask", type="primary"):
    if not context.strip() or not question.strip():
        st.warning("Please provide both a document and a question.")
    else:
        qa = get_model()
        with st.spinner("Searching the document..."):  # HCI principle - show that work is happening
            res = answer_question(qa, question, context, threshold)

        st.subheader("Answer")
        st.markdown(format_reply(res))
        if res["answer"] is not None:
            st.progress(res["score"], text="Model confidence")

st.info(
    "This model **extracts** answers from the document; it does not invent new text. "
    "Always check the quoted evidence."
)
