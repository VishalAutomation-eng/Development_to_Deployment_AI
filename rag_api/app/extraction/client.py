"""Structured-output LLM client (OpenAI-compatible: vLLM / Ollama), Task 4.

`guided=True` -> `response_format: json_schema`: server grammar se sirf schema-shaped JSON generate
karne deta hai (vLLM guided decoding). Ye SYNTAX/structure pakka karta hai, lekin meaning nahi:
galat date, buyer ko vendor likhna, ya arithmetic galat hona, sab "valid JSON" ho sakte hain.
Isliye Pydantic validation + business rules + retry phir bhi zaroori hain.
"""
from typing import NamedTuple, Protocol

import httpx


class StructuredLLM(Protocol):
    name: str

    async def complete(self, messages: list[dict], schema: dict | None, effort: str) -> str:
        """Model ka raw text (JSON hona chahiye, guarantee nahi)."""
        ...


class Reply(NamedTuple):
    text: str
    tokens: int          # prompt + completion (reasoning bhi), server ke `usage` se. Task 5 token budget.


class OpenAICompatibleLLM:
    def __init__(self, url: str, model: str, guided: bool = True, max_tokens: int = 6000,
                 timeout: float = 180) -> None:
        self.url, self.model, self.guided, self.max_tokens = url, model, guided, max_tokens
        # reasoning_effort sirf reasoning models (gpt-oss) samajhte hain; baaki ko mat bhejo
        self.reasoning = "gpt-oss" in model
        self.name = f"{model}{'' if guided else ' (no guided decoding)'}"
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=10))

    async def complete(self, messages: list[dict], schema: dict | None, effort: str) -> str:
        return (await self.chat(messages, schema, effort)).text

    async def chat(self, messages: list[dict], schema: dict | None = None, effort: str = "low",
                   max_tokens: int | None = None) -> Reply:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens or self.max_tokens,
                "temperature": 0}
        if self.reasoning:
            body["reasoning_effort"] = effort
        if schema is not None and self.guided:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "extraction", "schema": schema}}
        r = await self.http.post(self.url, json=body)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        if choice.get("finish_reason") == "length":
            # adha JSON: parse fail hoga aur retry chalega; message mein wajah bhi daal do
            content += "\n[truncated: max_tokens reached]"
        return Reply(content, int((data.get("usage") or {}).get("total_tokens") or 0))
