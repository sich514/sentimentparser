from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    twitter_bearer_token: str
    openai_api_key: str
    openai_chat_model: str = "gpt-4.1-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    sqlite_path: Path = Path("agent.db")
    ideas_json_path: Path = Path("ideas.json")
    twitter_base_url: str = "https://api.twitter.com/2"
    openai_base_url: str = "https://api.openai.com/v1"
    tweets_per_query: int = 100
    cluster_threshold: float = 0.8
    max_llm_concurrency: int = 10

    @staticmethod
    def from_env() -> "Settings":
        twitter_bearer_token = os.getenv("TWITTER_BEARER_TOKEN", "").strip()
        openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()

        if not twitter_bearer_token:
            raise ValueError("Missing TWITTER_BEARER_TOKEN environment variable")
        if not openai_api_key:
            raise ValueError("Missing OPENAI_API_KEY environment variable")

        return Settings(
            twitter_bearer_token=twitter_bearer_token,
            openai_api_key=openai_api_key,
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"),
            openai_embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
            sqlite_path=Path(os.getenv("SQLITE_PATH", "agent.db")),
            ideas_json_path=Path(os.getenv("IDEAS_JSON_PATH", "ideas.json")),
            tweets_per_query=int(os.getenv("TWEETS_PER_QUERY", "100")),
            cluster_threshold=float(os.getenv("CLUSTER_THRESHOLD", "0.8")),
            max_llm_concurrency=int(os.getenv("MAX_LLM_CONCURRENCY", "10")),
        )
