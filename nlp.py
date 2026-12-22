"""Summarization, keyword extraction, NER."""
from __future__ import annotations
from functools import lru_cache
import config
from core import chunk_text, get_embedder


@lru_cache(maxsize=1)
def _bart():
    # Loaded directly: newer transformers versions dropped the "summarization" pipeline task.
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tok = AutoTokenizer.from_pretrained(config.SUMMARY_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.SUMMARY_MODEL).eval()
    return tok, model, torch


def _generate(text: str, max_len: int, min_len: int) -> str:
    tok, model, torch = _bart()
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=1024)
    max_len = max(max_len, 20)
    min_len = max(10, min(min_len, max_len - 10))
    with torch.no_grad():
        ids = model.generate(**inputs, max_length=max_len, min_length=min_len,
                             num_beams=5, length_penalty=1.5, no_repeat_ngram_size=3,
                             repetition_penalty=1.2, early_stopping=True)
    return tok.decode(ids[0], skip_special_tokens=True)


def _strip_references(text: str) -> str:
    cut = max(text.rfind("References"), text.rfind("REFERENCES"))
    return text[:cut] if cut > len(text) * 0.5 else text


def summarize(text: str) -> str:
    """BART summary. Short text: one pass sized to the input. Long text (PDF):
    chunks sampled evenly across the paper, summarized, then summarized again."""
    text = " ".join(_strip_references(text).split())
    words = text.split()
    if len(words) < 30:
        return text
    if len(words) <= 600:
        mx = min(160, max(45, int(len(words) * 0.5)))
        return _generate(text, mx, int(mx * 0.5))
    size = 600
    chunks = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    if len(chunks) > 10:   # sample evenly: intro ... methods ... results ... conclusion
        chunks = [chunks[round(i * (len(chunks) - 1) / 9)] for i in range(10)]
    parts = [_generate(c, 90, 40) for c in chunks]
    return _generate(" ".join(parts), 180, 90)


def polish_summary(source: str, draft: str) -> str:
    """Llama 3.1 (Groq) rewrites the BART draft into a structured abstractive summary."""
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    from langchain_groq import ChatGroq
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You summarize ML research papers faithfully. Use ONLY the given text; "
                   "never invent facts. Rewrite in your own words, do not copy sentences."),
        ("human", "Paper text:\n{src}\n\nDraft summary:\n{draft}\n\n"
                  "Write a summary in exactly this format:\n"
                  "**Problem:** one sentence\n**Approach:** one or two sentences\n"
                  "**Key finding:** one sentence\n**Why it matters:** one sentence"),
    ])
    llm = ChatGroq(model=config.GROQ_MODEL, api_key=config.GROQ_API_KEY, temperature=0.2)
    return (prompt | llm | StrOutputParser()).invoke({"src": source[:6000], "draft": draft})


@lru_cache(maxsize=1)
def _kw():
    from keybert import KeyBERT
    return KeyBERT(model=get_embedder())


def extract_keywords(text: str, top_n: int = 10) -> list[tuple[str, float]]:
    kws = _kw().extract_keywords(text[:8000], keyphrase_ngram_range=(1, 2),
                                 stop_words="english", use_mmr=True,
                                 diversity=0.5, top_n=top_n)
    return [(k, round(float(s), 3)) for k, s in kws]


@lru_cache(maxsize=1)
def _ner():
    from transformers import pipeline
    return pipeline("ner", model=config.NER_MODEL, aggregation_strategy="simple")


# Heuristic lexicons: the HF NER model gives PER/ORG/MISC; ML-specific
# categories (models, datasets, metrics) are classified on top of it.
_METRICS = {"accuracy", "f1", "f1-score", "precision", "recall", "bleu", "rouge", "auc",
            "map", "perplexity", "mse", "rmse", "mae", "wer", "psnr", "ssim", "top-1", "top-5"}
_MODEL_HINTS = ("bert", "gpt", "resnet", "vgg", "lstm", "transformer", "t5", "bart", "llama",
                "yolo", "cnn", "gan", "vit", "xlnet", "roberta", "unet", "u-net", "densenet",
                "efficientnet", "mobilenet", "svm", "xgboost", "gru", "rnn")
_DATASET_HINTS = ("imagenet", "cifar", "mnist", "coco", "squad", "glue", "wikitext", "imdb",
                  "librispeech", "celeba", "pascal", "voc", "wmt", "dataset", "corpus", "benchmark")


def extract_entities(text: str) -> dict[str, list[str]]:
    out = {k: set() for k in ("Organizations", "Models", "Datasets", "Metrics", "Authors")}
    text = " ".join(text.split())[:6000]
    for ent in _ner()(text):
        w, g = ent["word"].strip(), ent["entity_group"]
        if len(w) < 2:
            continue
        lw = w.lower()
        if g == "PER":
            out["Authors"].add(w)
        elif g == "ORG":
            out["Organizations"].add(w)
        elif g == "MISC":
            if any(h in lw for h in _DATASET_HINTS):
                out["Datasets"].add(w)
            elif any(h in lw for h in _MODEL_HINTS):
                out["Models"].add(w)
    low = text.lower()
    for tok in low.replace(",", " ").replace(".", " ").replace("(", " ").replace(")", " ").split():
        if tok in _METRICS:
            out["Metrics"].add(tok.upper() if len(tok) <= 4 else tok.title())
        if any(tok == h or tok.startswith(h) for h in _DATASET_HINTS[:-3]):
            out["Datasets"].add(tok.upper() if len(tok) <= 6 else tok.title())
        if any(h in tok for h in _MODEL_HINTS) and len(tok) > 2:
            out["Models"].add(tok.upper() if len(tok) <= 5 else tok.title())
    return {k: sorted(v) for k, v in out.items()}