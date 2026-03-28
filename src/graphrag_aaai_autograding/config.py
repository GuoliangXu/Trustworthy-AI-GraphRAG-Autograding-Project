from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


@dataclass(slots=True)
class Settings:
    neo4j_uri: str
    neo4j_username: str
    neo4j_password: str
    neo4j_database: str = "neo4j"
    extraction_model: str = "gpt-4o-mini"
    grading_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    @classmethod
    def from_env(cls, env_file: str | Path | None = ".env") -> "Settings":
        if env_file:
            path = Path(env_file)
            if path.exists():
                load_dotenv(path, override=True)

        required = {
            "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
            "NEO4J_URI": os.getenv("NEO4J_URI"),
            "NEO4J_USERNAME": os.getenv("NEO4J_USERNAME"),
            "NEO4J_PASSWORD": os.getenv("NEO4J_PASSWORD"),
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise RuntimeError(
                "Missing required environment variables: " + ", ".join(missing)
            )

        return cls(
            neo4j_uri=required["NEO4J_URI"] or "",
            neo4j_username=required["NEO4J_USERNAME"] or "",
            neo4j_password=required["NEO4J_PASSWORD"] or "",
            neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
        )

    @property
    def neo4j_auth(self) -> tuple[str, str]:
        return (self.neo4j_username, self.neo4j_password)
