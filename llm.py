from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embedding_model: str,
        base_url: str = "https://api.openai.com/v1",
        max_concurrency: int = 10,
    ) -> None:
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self._client = httpx.AsyncClient(timeout=45)
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self.base_url = base_url.rstrip("/")
        self._sem = asyncio.Semaphore(max_concurrency)

    async def close(self) -> None:
        await self._client.aclose()

    async def _chat(self, prompt: str, max_tokens: int = 120) -> str:
        async with self._sem:
            payload = {
                "model": self.chat_model,
                "messages": [
                    {"role": "system", "content": "You are precise and concise."},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.1,
                "max_tokens": max_tokens,
            }
            response = await self._client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()

    async def is_real_complaint(self, tweet_text: str) -> bool:
        prompt = (
            "Does this tweet describe a real problem or frustration? "
            "Answer YES or NO only.\n\n"
            f"Tweet: {tweet_text}"
        )
        out = await self._chat(prompt, max_tokens=4)
        return out.strip().upper().startswith("YES")

    async def extract_problem(self, tweet_text: str) -> str:
        prompt = (
            "Extract the core user problem in one concise sentence.\n\n"
            f"Tweet: {tweet_text}"
        )
        return await self._chat(prompt, max_tokens=64)

    async def embedding(self, text: str) -> list[float]:
        async with self._sem:
            payload = {"model": self.embedding_model, "input": text}
            response = await self._client.post(
                f"{self.base_url}/embeddings", headers=self._headers, json=payload
            )
            response.raise_for_status()
            data = response.json()
            return data["data"][0]["embedding"]

    async def generate_idea(self, complaint_texts: list[str]) -> dict[str, str]:
        joined = "\n".join(f"- {t}" for t in complaint_texts)
        prompt = (
            "You are a startup founder. Based on these user complaints, generate:\n"
            "1. Startup idea\n2. Target audience\n3. Monetization model\n4. MVP description\n\n"
            "Return strict JSON with keys: startup_idea, target_audience, monetization_model, mvp_description.\n\n"
            f"Complaints:\n{joined}"
        )
        output = await self._chat(prompt, max_tokens=300)
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            logger.warning("Falling back to loose parsing for idea output")
            return {
                "startup_idea": output,
                "target_audience": "General users with this pain point",
                "monetization_model": "Subscription",
                "mvp_description": "Minimal workflow automation to solve the complaint.",
            }
