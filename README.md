# PaperPulse – AI Research Paper Intelligence

Dataset `CShorten/ML-ArXiv-Papers` · all-MiniLM-L6-v2 · FAISS · KeyBERT ·
facebook/bart-large-cnn · HF NER · LangChain + Groq (Llama 3.1)

## Run
```bash
pip install -r requirements.txt
cp .env.example .env      # add GROQ_API_KEY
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
