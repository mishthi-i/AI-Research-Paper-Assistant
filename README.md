# PaperPulse – AI Research Paper Intelligence
PaperPulse is a small Streamlit app that helps you make sense of machine learning research papers. You can search thousands of arXiv papers by meaning, upload your own PDF, summarize it, pull out keywords and entities, and compare two papers side by side.

I built it to avoid reading every abstract by hand. It's not perfect, but it saves a lot of time.

Dataset `CShorten/ML-ArXiv-Papers` · all-MiniLM-L6-v2 · FAISS · KeyBERT ·
facebook/bart-large-cnn · HF NER · LangChain + Groq (Llama 3.1)

## Features

Semantic search – type an idea ("contrastive learning for images") and get the closest papers, each with a similarity score. It works on the paper database or on your uploaded PDF.

Summarization – short summaries using BART. If you add a Groq API key, a second, cleaner summary is written on top of it (Problem / Approach / Key finding / Why it matters).

Keyword extraction – top keywords with relevance scores, using KeyBERT.

Entity extraction – finds authors, organizations, models, datasets and metrics.

Paper comparison – compares two papers on research objective, methodology, dataset, results and advantages, plus a short verdict.

PDF upload – extracts the text, splits it into chunks and keeps it in its own separate vector index, so it never mixes with the main paper database.

Caching – embeddings and the FAISS index are saved on disk, so only the first run is slow.

## Getting Started

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd YOUR_REPOSITORY_FOLDER
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file using the example:

```bash
cp .env.example .env
```

Add your Groq API key to the `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

The Groq API key is optional. Core features can run without it, subject to the application's implementation.

### 4. Run the application

```bash
streamlit run app.py
```

## Layout
| File | Purpose |
|---|---|
| `config.py` | env vars, constants |
| `core.py` | dataset loading, embeddings, cached FAISS, PDF extraction/chunking, separate PDF store |
| `nlp.py` | BART summarizer, KeyBERT, NER |
| `comparison.py` | LangChain + Groq comparison (5 aspects) |
| `app.py` | colorful Streamlit UI |

The FAISS index is cached in `cache/` (keyed by dataset size); the first run downloads models and builds it.
Uploaded PDFs get their own index (`cache/pdf_<name>.*`), never mixed with the paper database.

## Notes
- Similarity = cosine (normalised vectors + inner product).
- NER: `dslim/bert-large-NER` gives people/orgs/misc; Models, Datasets and Metrics use keyword lexicons on top. For better precision, swap `NER_MODEL` in `.env` for a scientific-NER model.
