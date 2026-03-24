from __future__ import annotations

import hashlib
import json
from pathlib import Path

from database import IdeaRecord


def cluster_id_from_texts(texts: list[str]) -> str:
    digest = hashlib.sha1("|".join(sorted(texts)).encode("utf-8")).hexdigest()
    return digest[:12]


def idea_record(cluster_texts: list[str], idea_payload: dict[str, str]) -> IdeaRecord:
    return IdeaRecord(
        cluster_id=cluster_id_from_texts(cluster_texts),
        startup_idea=idea_payload.get("startup_idea", "").strip(),
        target_audience=idea_payload.get("target_audience", "").strip(),
        monetization_model=idea_payload.get("monetization_model", "").strip(),
        mvp_description=idea_payload.get("mvp_description", "").strip(),
        source_problem_count=len(cluster_texts),
    )


def save_ideas_json(path: Path, ideas: list[IdeaRecord]) -> None:
    payload = [
        {
            "cluster_id": idea.cluster_id,
            "startup_idea": idea.startup_idea,
            "target_audience": idea.target_audience,
            "monetization_model": idea.monetization_model,
            "mvp_description": idea.mvp_description,
            "source_problem_count": idea.source_problem_count,
        }
        for idea in ideas
    ]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
