# ResearchLens AI

An AI-powered Research Paper Intelligence System built using NLP.

## Problem Statement

Searching for research papers by keyword often misses relevant work that uses different
terminology for the same idea, and reading full abstracts to judge relevance is slow.
This project builds a semantic search pipeline over ~15,000 ML papers that lets you query
in plain English, get back the most relevant papers ranked by meaning, auto-generated
summaries, extracted keywords, and a direct comparison between any two papers.

## Example Output

**Query:** `deep learning for medical image analysis`

```
Paper 1
Similarity: 0.84
Title: ...
Summary: ...
Keywords: CNN, medical imaging, MRI, segmentation, deep learning

Paper 2
Similarity: 0.79
...
```

**Comparison:** `Paper A` vs `Paper B`

| Feature       | Paper A | Paper B |
|---------------|---------|---------|
| Similarity    | 0.81                |
| Shared Keywords | transformer, attention |
| Unique to A   | vision, CNN |
| Unique to B   | NLP, BERT |
| Verdict       | Loosely related — some shared themes |

## Features

- Semantic Search using Sentence Transformers
- FAISS Vector Database
- Research Paper Summarization
- Keyword Extraction using KeyBERT
- LangChain Integration
- Paper Comparison

## Tech Stack

- Python
- Sentence Transformers
- FAISS
- Hugging Face Transformers
- KeyBERT
- LangChain
- Pandas
- Google Colab

## Dataset

ML-ArXiv Papers Dataset

## Future Improvements

- Streamlit Web App
- PDF Upload
- Citation Recommendation
- Research Trend Visualization
