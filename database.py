from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


@dataclass
class TweetRecord:
    tweet_id: str
    text: str
    author_id: str
    created_at: str
    query: str


@dataclass
class ProblemRecord:
    tweet_id: str
    is_complaint: bool
    problem_text: str | None
    embedding: list[float] | None


@dataclass
class IdeaRecord:
    cluster_id: str
    startup_idea: str
    target_audience: str
    monetization_model: str
    mvp_description: str
    source_problem_count: int


class Database:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS raw_tweets (
                    tweet_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    author_id TEXT,
                    created_at TEXT,
                    query TEXT NOT NULL,
                    fetched_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS problems (
                    tweet_id TEXT PRIMARY KEY,
                    is_complaint INTEGER NOT NULL,
                    problem_text TEXT,
                    embedding_json TEXT,
                    processed_at TEXT NOT NULL,
                    FOREIGN KEY(tweet_id) REFERENCES raw_tweets(tweet_id)
                );

                CREATE TABLE IF NOT EXISTS ideas (
                    cluster_id TEXT PRIMARY KEY,
                    startup_idea TEXT NOT NULL,
                    target_audience TEXT NOT NULL,
                    monetization_model TEXT NOT NULL,
                    mvp_description TEXT NOT NULL,
                    source_problem_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_raw_tweets(self, tweets: Iterable[TweetRecord]) -> int:
        now = datetime.utcnow().isoformat()
        rows = [
            (t.tweet_id, t.text, t.author_id, t.created_at, t.query, now)
            for t in tweets
        ]
        if not rows:
            return 0
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO raw_tweets (tweet_id, text, author_id, created_at, query, fetched_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(tweet_id) DO UPDATE SET
                    text=excluded.text,
                    author_id=excluded.author_id,
                    created_at=excluded.created_at,
                    query=excluded.query,
                    fetched_at=excluded.fetched_at
                """,
                rows,
            )
        return len(rows)

    def list_raw_tweets(self) -> list[TweetRecord]:
        with self.connect() as conn:
            result = conn.execute(
                "SELECT tweet_id, text, author_id, created_at, query FROM raw_tweets"
            ).fetchall()
        return [TweetRecord(**dict(r)) for r in result]

    def save_problems(self, problems: Iterable[ProblemRecord]) -> int:
        now = datetime.utcnow().isoformat()
        rows = []
        for p in problems:
            rows.append(
                (
                    p.tweet_id,
                    1 if p.is_complaint else 0,
                    p.problem_text,
                    json.dumps(p.embedding) if p.embedding is not None else None,
                    now,
                )
            )
        if not rows:
            return 0
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO problems (tweet_id, is_complaint, problem_text, embedding_json, processed_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tweet_id) DO UPDATE SET
                    is_complaint=excluded.is_complaint,
                    problem_text=excluded.problem_text,
                    embedding_json=excluded.embedding_json,
                    processed_at=excluded.processed_at
                """,
                rows,
            )
        return len(rows)

    def list_problem_rows(self) -> list[sqlite3.Row]:
        with self.connect() as conn:
            return conn.execute(
                """
                SELECT p.tweet_id, p.problem_text, p.embedding_json, r.text AS tweet_text
                FROM problems p
                JOIN raw_tweets r ON r.tweet_id = p.tweet_id
                WHERE p.is_complaint = 1
                  AND p.problem_text IS NOT NULL
                  AND p.embedding_json IS NOT NULL
                """
            ).fetchall()

    def save_ideas(self, ideas: Iterable[IdeaRecord]) -> int:
        now = datetime.utcnow().isoformat()
        rows = [
            (
                i.cluster_id,
                i.startup_idea,
                i.target_audience,
                i.monetization_model,
                i.mvp_description,
                i.source_problem_count,
                now,
            )
            for i in ideas
        ]
        if not rows:
            return 0
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO ideas (
                    cluster_id,
                    startup_idea,
                    target_audience,
                    monetization_model,
                    mvp_description,
                    source_problem_count,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cluster_id) DO UPDATE SET
                    startup_idea=excluded.startup_idea,
                    target_audience=excluded.target_audience,
                    monetization_model=excluded.monetization_model,
                    mvp_description=excluded.mvp_description,
                    source_problem_count=excluded.source_problem_count,
                    created_at=excluded.created_at
                """,
                rows,
            )
        return len(rows)
