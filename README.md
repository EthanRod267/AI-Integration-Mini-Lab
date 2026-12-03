# AI-Integration-Mini-Lab

A Streamlit mini-chatbot that **answers domain-specific questions about a document** using a Hugging Face model. Upload or paste a `.txt` document, ask a question, and the bot returns the answer, a confidence score, and the exact sentence from the document it used as evidence.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run aiTools-App2.py   # chat interface
streamlit run aiTools-App.py    # single-question form
python aiTools.py               # quick command-line test, no UI
```

## Project structure

| File | Role |
| --- | --- |
| [aiTools.py](aiTools.py) | Model and question-answering logic (no UI). Loads the model, finds the answer span, and builds the evidence sentence and reply text. Run it directly for a command-line test. |
| [aiTools-App.py](aiTools-App.py) | Streamlit **single-question** app: a document, a question box, and an **Ask** button. |
| [aiTools-App2.py](aiTools-App2.py) | Streamlit **chat** app: sidebar document upload, confidence slider, and chat history. |
| [data/sample_document.txt](data/sample_document.txt) | Sample document loaded by default. |

Both apps import their logic from `aiTools.py`, so the model code is written once and shared.

The model (~500 MB) downloads from the Hugging Face Hub on first run and is cached afterwards. No API key is required.

Try it with the included sample document [data/sample_document.txt](data/sample_document.txt):

| Question | Expected answer |
| --- | --- |
| Who introduced the transformer architecture? | Google researchers |
| How can developers reduce bias? | auditing datasets, testing models on diverse examples, ... |
| What is a model card? | a short document that describes how a model was trained ... |
| What is the capital of France? | *"This document doesn't seem to contain the answer..."* (not in the document) |
| How many models does Hugging Face host? | more than one million |

## Model

| | |
| --- | --- |
| **Model name** | `deepset/roberta-base-squad2` |
| **Source** | Hugging Face Hub: <https://huggingface.co/deepset/roberta-base-squad2> (by deepset, CC-BY-4.0 license) |
| **Task** | Extractive question answering |
| **Base model / data** | RoBERTa-base fine-tuned on SQuAD 2.0 |

### Rationale for selection

- **Fits the task:** the lab asks for a chatbot that answers questions about a small document. Extractive QA does exactly that: it finds the span of the document that answers the question.
- **Less hallucination:** an extractive model can only return text that already exists in the document. It can't make up facts, so every answer can be checked against the evidence shown.
- **Knows when to say "I don't know":** SQuAD 2.0 includes unanswerable questions, so the model can return "no answer". Together with the confidence threshold, this stops it from guessing.
- **Lightweight and free:** at about 125M parameters it runs on a normal laptop CPU in about a second, with no paid API and no API key to manage.
- **Private:** the document never leaves the user's machine.

I considered and rejected two alternatives. A generative LLM through the OpenAI API is more fluent, but it costs money, needs a secret key, sends data to a third party, and can hallucinate. `distilbert-base-cased-distilled-squad` is smaller, but it was trained on SQuAD 1.1, so it always returns *some* answer, even when the document doesn't contain one.

## API usage

The app uses the Hugging Face `transformers` **Auto classes** to download the model from the Hub and run it locally with PyTorch:

```python
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

tokenizer = AutoTokenizer.from_pretrained("deepset/roberta-base-squad2")
model = AutoModelForQuestionAnswering.from_pretrained("deepset/roberta-base-squad2")

inputs = tokenizer(question, document_text, return_tensors="pt", truncation="only_second")
outputs = model(**inputs)
# outputs.start_logits / outputs.end_logits score every token as the
# start / end of the answer; the best (start, end) pair is the answer span.
```

- `from_pretrained(...)` downloads the model weights and tokenizer from the Hub the first time it runs, then loads them from the local cache. `@st.cache_resource` keeps the model in memory, so it loads once, not on every Streamlit rerun.
- `run_model()` in [aiTools.py](aiTools.py) splits long documents into overlapping 384-token windows (`stride=128`), so documents longer than the model's 512-token limit still work. It turns the logits into probabilities (softmax), and picks the highest-scoring answer span across all windows.
- Token 0 (`<s>`) is the model's **"no answer"** option. If it beats every real span, the bot says the document doesn't contain the answer.
- I didn't use the high-level `pipeline("question-answering")` helper because Transformers v5 removed it. Calling the model directly works on both v4 and v5.
- `score` drives the **confidence threshold** (adjustable in the sidebar). `start` and `end` locate the **evidence sentence** shown to the user.
- `st.session_state` stores the chat history. `st.chat_input` and `st.chat_message` provide the chat UI.

## Agile process

I ran the project as three short sprints from a small product backlog of user stories.

### Product backlog (user stories)

| ID | User story | Priority | Status |
| --- | --- | --- | --- |
| US1 | As a student, I want to ask a question in plain English and get an answer from a document. | Must | Done |
| US2 | As a user, I want to upload or paste my own document. | Must | Done |
| US3 | As a user, I want to see *where* in the document the answer came from, so I can verify it. | Should | Done |
| US4 | As a user, I want the bot to tell me when it doesn't know, instead of guessing. | Should | Done |
| US5 | As a user, I want my conversation history kept on screen. | Could | Done |
| US6 | As a user, I want answers from multiple documents at once. | Won't (this release) | Backlog |

### Sprints

1. **Sprint 1: Spike & prototype.** I tried Mellea with a local Ollama/Granite model, writing first versions of `aiTools.py`, `aiTools-App.py` and `aiTools-App2.py` to learn prompting and Streamlit UIs. This prototype is kept in the git history (commit `7905652`). *Retrospective:* the generative model sometimes answered off-topic questions confidently, and the lab requires Hugging Face or OpenAI, so I switched to a Hugging Face model.
2. **Sprint 2: MVP (US1, US2, US5).** I built a single-file chat app with the Hugging Face question-answering model, document upload and paste, and chat history. *Review:* answers were correct, but users couldn't tell how much to trust them.
3. **Sprint 3: Trust features (US3, US4).** Transformers v5 had removed the `question-answering` pipeline, so I rewrote inference to call `AutoModelForQuestionAnswering` directly. I added the confidence score, an adjustable threshold, the "no answer" response, and the evidence quote. *Review:* tested against the sample questions in the table above.
4. **Sprint 4: Refactor.** I split the single file into a UI-free logic module ([aiTools.py](aiTools.py)) and two front-ends that share it: [aiTools-App.py](aiTools-App.py), a form, and [aiTools-App2.py](aiTools-App2.py), a chat. Each part can now be tested on its own (`python aiTools.py`), and the model code isn't duplicated. *Review:* both apps and the command-line test give the same answers as before.

**Definition of done:** the feature works in the running app, has been tested with the sample document, and is documented in this README.

## Reflection on responsible AI use

AI tools are useful, but they need careful use. My bot uses an extractive model, so it can only quote the document. This lowers the risk of hallucination, but the answers are only as accurate and fair as the document itself. The model was also fine-tuned on SQuAD, which comes from English Wikipedia. Because of that, it may do worse on informal writing, other dialects, or topics that are under-represented in Wikipedia, which is a form of bias. To be transparent, the app shows a confidence score and the exact evidence sentence. It also refuses to answer below a set confidence threshold instead of guessing. Because the model runs locally, private documents never go to a third-party server. Still, the tool should support human judgment, not replace it. Users should verify important answers before relying on them for grades, health, or other high-stakes decisions.
