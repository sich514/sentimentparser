from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from database import TweetRecord

logger = logging.getLogger(__name__)


class TwitterClient:
    def __init__(self, bearer_token: str, base_url: str = "https://api.twitter.com/2") -> None:
        self.bearer_token = bearer_token
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=30)

    async def close(self) -> None:
        await self._client.aclose()

    async def fetch_recent_tweets(self, query: str, max_results: int = 100) -> list[TweetRecord]:
        url = f"{self.base_url}/tweets/search/recent"
        headers = {"Authorization": f"Bearer {self.bearer_token}"}
        params = {
            "query": f"{query} lang:en -is:retweet",
            "max_results": max(10, min(100, max_results)),
            "tweet.fields": "author_id,created_at",
        }

        for attempt in range(3):
            try:
                response = await self._client.get(url, headers=headers, params=params)
                if response.status_code == 429 and attempt < 2:
                    backoff = 2 ** attempt
                    logger.warning("Twitter rate-limited", extra={"query": query, "backoff": backoff})
                    await asyncio.sleep(backoff)
                    continue
                response.raise_for_status()
                payload: dict[str, Any] = response.json()
                data = payload.get("data", [])
                tweets: list[TweetRecord] = []
                for item in data:
                    tweets.append(
                        TweetRecord(
                            tweet_id=item["id"],
                            text=item.get("text", "").strip(),
                            author_id=item.get("author_id", ""),
                            created_at=item.get("created_at", ""),
                            query=query,
                        )
                    )
                logger.info("Fetched tweets", extra={"query": query, "count": len(tweets)})
                return tweets
            except httpx.HTTPError:
                if attempt == 2:
                    raise
                await asyncio.sleep(1.5 * (attempt + 1))

        return []
