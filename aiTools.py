"""Model + question-answering logic (no Streamlit code).

Shared by the two Streamlit front-ends:
    aiTools-App.py   -> single-question form
    aiTools-App2.py  -> chat interface

Run this file directly for a quick command-line test:
    python aiTools.py
"""

from pathlib import Path

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL_NAME = "deepset/roberta-base-squad2"
SAMPLE_DOC = Path(__file__).parent / "data" / "sample_document.txt"

# Below this confidence the apps say they could not find an answer instead of guessing.
DEFAULT_THRESHOLD = 0.20
MAX_ANSWER_TOKENS = 60


def load_sample_document() -> str:
    return SAMPLE_DOC.read_text(encoding="utf-8") if SAMPLE_DOC.exists() else ""


def load_qa_model():
    """Download (first run only) and load the tokenizer + model from the Hugging Face Hub."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def run_model(qa, question: str, context: str) -> dict:
    """Extractive QA: find the span of `context` that best answers `question`.

    Long documents are split into overlapping 384-token windows. The model
    scores every token as a possible answer start/end; token 0 (<s>) means
    "no answer in this window" (SQuAD 2.0 behaviour).
    """
    tokenizer, model = qa
    enc = tokenizer(
        question, context,
        truncation="only_second", max_length=384, stride=128,
        return_overflowing_tokens=True, return_offsets_mapping=True,
        padding=True, return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping")
    enc.pop("overflow_to_sample_mapping", None)

    with torch.no_grad():
        out = model(**enc)

    best = {"score": 0.0, "start": 0, "end": 0}
    null_score = 1.0
    for w in range(enc["input_ids"].shape[0]):
        seq_ids = enc.sequence_ids(w)
        # Only context tokens (and the <s> "no answer" token) may be chosen.
        allowed = torch.tensor([s == 1 for s in seq_ids])
        allowed[0] = True
        p_start = out.start_logits[w].masked_fill(~allowed, -1e9).softmax(-1)
        p_end = out.end_logits[w].masked_fill(~allowed, -1e9).softmax(-1)

        null_score = min(null_score, float(p_start[0] * p_end[0]))

        # Score every (start, end) pair with start <= end < start + MAX_ANSWER_TOKENS.
        pair = torch.outer(p_start, p_end).triu().tril(MAX_ANSWER_TOKENS - 1)
        pair[0, :] = 0  # exclude the "no answer" token from real spans
        pair[:, 0] = 0
        idx = int(pair.argmax())
        s, e = divmod(idx, pair.shape[1])
        if float(pair[s, e]) > best["score"]:
            best = {
                "score": float(pair[s, e]),
                "start": int(offsets[w][s][0]),
                "end": int(offsets[w][e][1]),
            }

    if null_score > best["score"]:
        return {"answer": "", "score": null_score, "start": 0, "end": 0}
    best["answer"] = context[best["start"]:best["end"]]
    return best


def answer_question(qa, question: str, context: str, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Return the answer, its confidence, and the source sentence it came from.

    `reason` is "none" when the model thinks the document has no answer,
    "low" when an answer was found but is below the confidence threshold.
    """
    result = run_model(qa, question, context)
    answer = result["answer"].strip()
    score = float(result["score"])

    if not answer:
        return {"answer": None, "score": score, "evidence": None, "reason": "none"}
    if score < threshold:
        return {"answer": None, "score": score, "evidence": None, "reason": "low"}

    # Show the surrounding sentence so the user can verify the answer themselves.
    start, end = result["start"], result["end"]
    left = max(context.rfind(".", 0, start) + 1, context.rfind("\n", 0, start) + 1)
    right_dot = context.find(".", end)
    right = len(context) if right_dot == -1 else right_dot + 1
    evidence = context[left:right].strip()

    return {"answer": answer, "score": score, "evidence": evidence, "reason": None}


def format_reply(res: dict) -> str:
    """Turn an answer_question() result into Markdown for the UI."""
    if res["answer"] is None and res["reason"] == "none":
        return "This document doesn't seem to contain the answer to that question, so I won't guess."
    if res["answer"] is None:
        return (
            f"I found a possible answer, but my confidence ({res['score']:.0%}) is below "
            "the threshold. Try rephrasing the question or lowering the threshold."
        )
    return (
        f"**{res['answer']}**\n\n"
        f"Confidence: {res['score']:.0%}\n\n"
        f"> Evidence: {res['evidence']}"
    )


if __name__ == "__main__":
    qa = load_qa_model()
    doc = load_sample_document()
    for q in [
        "Who introduced the transformer architecture?",
        "How can developers reduce bias?",
        "What is the capital of France?",
    ]:
        res = answer_question(qa, q, doc)
        print(f"Q: {q}\nA: {format_reply(res)}\n")
