"""Answer-generation backends.

* ExtractiveLLM - no model at all: picks the sentences from the retrieved
                  chunks that best overlap the question. Lets the service run
                  (and be tested) with zero dependencies on external services.
* OllamaLLM     - local chat model through Ollama's /api/chat.
* OpenAILLM     - any OpenAI-compatible /chat/completions endpoint.
"""

from __future__ import annotations

import re
from typing import Protocol

import httpx

from .config import Settings
from .embeddings import content_terms, tokenize

_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, contexts: list[str], question: str) -> str:
        ...


class ExtractiveLLM:
    name = "extractive"

    def complete(self, system: str, user: str, contexts: list[str], question: str) -> str:
        q_terms = set(content_terms(question))
        scored: list[tuple[float, int, str]] = []
        for i, ctx in enumerate(contexts, start=1):
            for sentence in _SENTENCE.split(ctx):
                sentence = sentence.strip()
                if sentence.startswith("#") or len(sentence.split()) < 3:
                    continue  # skip headings and fragments
                terms = set(tokenize(sentence))
                if not terms or not q_terms:
                    continue
                overlap = len(q_terms & terms) / len(q_terms)
                if overlap > 0:
                    scored.append((overlap, i, sentence.strip()))
        if not scored:
            return "I could not find the answer in the provided documents."
        scored.sort(key=lambda s: (-s[0], s[1]))
        # Keep the best sentence, plus a second one only if it is nearly as relevant.
        best = [s for s in scored[:2] if s[0] >= scored[0][0] * 0.75]
        return " ".join(f"{sentence} [{idx}]" for _, idx, sentence in best)


class OllamaLLM:
    def __init__(self, settings: Settings):
        self.url = settings.ollama_url.rstrip("/") + "/api/chat"
        self.model = settings.ollama_chat_model
        self.timeout = settings.request_timeout_s
        self.name = f"ollama:{self.model}"

    def complete(self, system: str, user: str, contexts: list[str], question: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        resp = httpx.post(self.url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


class OpenAILLM:
    def __init__(self, settings: Settings):
        self.url = settings.openai_base_url.rstrip("/") + "/chat/completions"
        self.model = settings.openai_chat_model
        self.headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
        self.timeout = settings.request_timeout_s
        self.name = f"openai:{self.model}"

    def complete(self, system: str, user: str, contexts: list[str], question: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        resp = httpx.post(self.url, headers=self.headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def build_llm(settings: Settings) -> LLM:
    backend = settings.llm_backend.lower()
    if backend == "extractive":
        return ExtractiveLLM()
    if backend == "ollama":
        return OllamaLLM(settings)
    if backend == "openai":
        return OpenAILLM(settings)
    raise ValueError(f"Unknown LLM_BACKEND '{settings.llm_backend}' (use extractive, ollama or openai)")
