from __future__ import annotations

import argparse
import asyncio
import json
import logging
from typing import Any

from clustering import ProblemItem, cluster_problems
from config import Settings
from database import Database, ProblemRecord
from ideas import idea_record, save_ideas_json
from llm import LLMClient
from twitter_client import TwitterAPIError, TwitterClient


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key.startswith("_") or key in {
                "name",
                "msg",
                "args",
                "levelname",
                "levelno",
                "pathname",
                "filename",
                "module",
                "exc_info",
                "exc_text",
                "stack_info",
                "lineno",
                "funcName",
                "created",
                "msecs",
                "relativeCreated",
                "thread",
                "threadName",
                "processName",
                "process",
            }:
                continue
            payload[key] = value
        return json.dumps(payload)


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers = [handler]


QUERIES = [
    "I hate",
    "this is so annoying",
    "why is there no",
    "frustrated with",
    "I wish there was",
]


async def fetch_only() -> None:
    settings = Settings.from_env()
    db = Database(settings.sqlite_path)
    db.init()

    twitter = TwitterClient(settings.twitter_bearer_token, settings.twitter_base_url)
    try:
        all_tweets = []
        for query in QUERIES:
            try:
                tweets = await twitter.fetch_recent_tweets(query, max_results=settings.tweets_per_query)
                all_tweets.extend(tweets)
            except TwitterAPIError as exc:
                logging.error(
                    "Twitter API access error",
                    extra={"query": query, "error": str(exc)},
                )
                raise
        saved = db.save_raw_tweets(all_tweets)
        logging.info("Saved raw tweets", extra={"count": saved})
    finally:
        await twitter.close()


async def generate_only() -> None:
    settings = Settings.from_env()
    db = Database(settings.sqlite_path)
    db.init()

    llm = LLMClient(
        api_key=settings.openai_api_key,
        chat_model=settings.openai_chat_model,
        embedding_model=settings.openai_embedding_model,
        base_url=settings.openai_base_url,
        max_concurrency=settings.max_llm_concurrency,
    )

    try:
        raw = db.list_raw_tweets()
        logging.info("Loaded raw tweets", extra={"count": len(raw)})

        async def process_tweet(t):
            is_complaint = await llm.is_real_complaint(t.text)
            if not is_complaint:
                return ProblemRecord(t.tweet_id, False, None, None)
            problem = await llm.extract_problem(t.text)
            embedding = await llm.embedding(problem)
            return ProblemRecord(t.tweet_id, True, problem, embedding)

        processed = await asyncio.gather(*(process_tweet(t) for t in raw))
        db.save_problems(processed)

        rows = db.list_problem_rows()
        items: list[ProblemItem] = []
        for r in rows:
            items.append(
                ProblemItem(
                    tweet_id=r["tweet_id"],
                    problem_text=r["problem_text"],
                    embedding=json.loads(r["embedding_json"]),
                )
            )

        clusters = cluster_problems(items, threshold=settings.cluster_threshold)
        logging.info("Clusters built", extra={"cluster_count": len(clusters)})

        idea_records = []
        for cluster in clusters:
            complaints = [c.problem_text for c in cluster]
            idea_payload = await llm.generate_idea(complaints)
            idea_records.append(idea_record(complaints, idea_payload))

        db.save_ideas(idea_records)
        save_ideas_json(settings.ideas_json_path, idea_records)
        logging.info("Ideas generated", extra={"count": len(idea_records), "file": str(settings.ideas_json_path)})
    finally:
        await llm.close()


async def run_agent() -> None:
    await fetch_only()
    await generate_only()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Startup idea discovery agent")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run_agent", help="Fetch tweets and generate startup ideas")
    sub.add_parser("fetch_only", help="Only fetch and persist tweets")
    sub.add_parser("generate_only", help="Generate complaints/problems/ideas from stored tweets")

    return parser


def main() -> None:
    setup_logging()
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "run_agent":
            asyncio.run(run_agent())
        elif args.command == "fetch_only":
            asyncio.run(fetch_only())
        elif args.command == "generate_only":
            asyncio.run(generate_only())
    except TwitterAPIError as exc:
        logging.error("Startup agent failed due to Twitter API permissions", extra={"error": str(exc)})
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
