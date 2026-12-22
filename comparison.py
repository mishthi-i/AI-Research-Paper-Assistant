"""LangChain + Groq (LLM) paper comparison."""
from __future__ import annotations
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import config

ASPECTS = ["Research Objective", "Methodology", "Dataset", "Results", "Advantages"]

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are an expert ML researcher. Compare two papers using ONLY the text "
               "given. If an aspect is not stated, write 'Not stated'. Reply with JSON only."),
    ("human", "Paper A:\n{a}\n\nPaper B:\n{b}\n\n"
              "Return a JSON object with keys {aspects}. Each value is an object "
              "{{\"paper_a\": str, \"paper_b\": str}} (1-2 sentences each). "
              "Add key \"verdict\": a short overall comparison."),
])


def compare_papers(text_a: str, text_b: str) -> dict:
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    from langchain_groq import ChatGroq
    llm = ChatGroq(model=config.GROQ_MODEL, api_key=config.GROQ_API_KEY, temperature=0.2)
    raw = (_PROMPT | llm | StrOutputParser()).invoke(
        {"a": text_a[:6000], "b": text_b[:6000], "aspects": ", ".join(f'"{a}"' for a in ASPECTS)})
    raw = raw[raw.find("{"): raw.rfind("}") + 1]   # tolerate extra text / code fences
    return json.loads(raw)