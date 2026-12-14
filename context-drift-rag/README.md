
# Context Drift in Conversational RAG

A research project studying how conversational history can cause
context drift, retrieval errors, and hallucinations in Retrieval
Augmented Generation (RAG) systems.

The project compares:

1. Baseline LLM
2. Standard RAG
3. Conversational RAG
4. History-Aware RAG

under controlled conversation-history conditions.

---

# Person A — Foundation Builder

Person A is responsible for the core RAG infrastructure:

- Phase 1 — Basic LLM
- Phase 2 — Standard RAG
- Phase 3 — Conversational RAG

The output of these phases is handed to Person B for experimentation
and evaluation.

---

# Phase 1 — Basic LLM

Phase 1 provides a simple:

```text
Question → LLM → Answer
````

implementation using a local Ollama model.

### Model

```text
llama3.2
```

No OpenAI API or paid API is required.

### Run

```bash
python src/phase1_llm.py
```

---

# Phase 2 — Standard RAG

Phase 2 implements:

```text
Question
   ↓
Retriever
   ↓
Relevant Documents
   ↓
LLM
   ↓
Answer
```

### Components

* TopiOCQA validation data
* Document loading
* Recursive character chunking
* Ollama embeddings
* Chroma vector database
* Similarity retrieval
* Local LLM generation
* Retrieved source display

### Configuration

```text
LLM: llama3.2
Embedding model: nomic-embed-text
Vector store: Chroma
Chunk size: 800 characters
Chunk overlap: 100 characters
Top-K retrieval: 4
```

### Run

```bash
python src/phase2_rag.py
```

The first run creates:

```text
data/chroma_db/
```

Subsequent runs load the existing vector store.

---

# Phase 3 — Conversational RAG

Phase 3 adds explicit multi-turn conversation history.

The architecture is:

```text
Current Question
       ↓
    Chroma
       ↓
Retrieved Context
       +
Conversation History
       +
Current Question
       ↓
    llama3.2
       ↓
     Answer
       ↓
Updated History
```

Conversation history is explicitly stored as:

```python
[
    ("User", "..."),
    ("Assistant", "..."),
    ...
]
```

This is intentional because later experiments need direct control
over the conversation history.

### Run

```bash
python src/phase3_conversational_rag.py
```

### Interactive commands

```text
history
```

Displays the current conversation history.

```text
clear
```

Clears the current conversation history.

```text
relevant
```

Loads a predefined relevant history for controlled testing.

```text
exit
```

Exits the program.

---

# Dataset

The project uses the TopiOCQA validation split.

The current local knowledge base contains:

```text
30 conversations
382 conversation turns
301 unique grounding passages
334 chunks
```

The grounding passages are extracted from the dataset's
`Gold_passage` field.

Metadata is stored in:

```text
data/documents/_meta.json
```

The metadata links conversation turns to their corresponding
grounding passage files.

---

# Project Structure

```text
context-drift-rag/
│
├── data/
│   ├── documents/
│   │   ├── passage_0000.txt
│   │   ├── passage_0001.txt
│   │   ├── ...
│   │   └── _meta.json
│   │
│   └── chroma_db/
│
├── src/
│   ├── load_topiocqa.py
│   ├── phase1_llm.py
│   ├── phase2_rag.py
│   └── phase3_conversational_rag.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Setup

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Install the required Ollama models:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

---

# Preparing the Knowledge Base

Run:

```bash
python src/load_topiocqa.py
```

This creates the local grounding passages under:

```text
data/documents/
```

Then run:

```bash
python src/phase2_rag.py
```

This creates the Chroma vector database under:

```text
data/chroma_db/
```

---

# Important

`data/chroma_db/` is excluded from Git because it is a generated
artifact.

If the vector database needs to be regenerated, delete:

```text
data/chroma_db/
```

and run:

```bash
python src/phase2_rag.py
```

again.

---

# Person A → Person B Handoff

Person A provides:

### Knowledge Base

```text
data/documents/
```

Contains the grounding passages and metadata.

### Vector Store

```text
data/chroma_db/
```

Contains the Chroma embeddings.

### Conversational RAG

```text
src/phase3_conversational_rag.py
```

Provides:

* Current-question retrieval
* Explicit conversation history
* History inspection
* History clearing
* Controlled history injection

The central interface is:

```python
rag.set_history(history)
```

where `history` has the form:

```python
[
    ("User", "..."),
    ("Assistant", "..."),
    ...
]
```

Person B can therefore supply controlled conversation histories
without rebuilding the RAG pipeline.

---

# Person B — Experiment & Analysis Layer

Person B will build on top of this foundation.

### Phase 4

Controlled history dataset:

* Relevant history
* Irrelevant history
* Contradictory history
* Misleading history
* Very long history

### Phase 5

History-Aware RAG / history analyzer.

### Phase 6

Evaluation and comparison:

* Answer correctness
* Faithfulness / hallucination
* Retrieval quality
* Comparison across history conditions

### Phase 7

Streamlit dashboard for visualizing experimental results.

---

# Experimental Principle

The baseline systems should use the same:

* LLM
* Embedding model
* Knowledge base
* Chunking configuration
* Retrieval configuration

where possible.

The primary experimental variable should be the treatment of
conversation history.

This helps isolate the effect of conversational context drift.

Phase 3 intentionally retrieves documents using only the raw current
question. Conversation history is provided to the LLM only during
answer generation and is not used for query reformulation or retrieval.
This represents the naive Conversational RAG baseline. History-aware
query reformulation and history analysis are reserved for Phase 5.


---

# Current Status

## Person A

* [x] Phase 1 — Basic LLM
* [x] Phase 2 — Standard RAG
* [x] Phase 3 — Conversational RAG
* [x] Explicit history storage
* [x] Controlled history injection
* [x] Knowledge base preparation
* [x] Chroma vector store

## Person B

* [ ] Phase 4 — Controlled test dataset
* [ ] Phase 5 — History-Aware RAG
* [ ] Phase 6 — Evaluation pipeline
* [ ] Phase 7 — Streamlit dashboard




