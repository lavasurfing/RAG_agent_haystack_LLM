from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    api_key: str
    chat_model: str
    embed_model: str
    data_dir: Path
    index_path: Path
    top_k: int
    retrieve_k: int
    rerank_model: str
    split_length: int = 200
    split_overlap: int = 40


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("COHERE_API_KEY") or os.getenv("CO_API_KEY") or ""
    if not api_key:
        raise RuntimeError(
            "Set COHERE_API_KEY (or CO_API_KEY) in .env. See .env.example."
        )
    data_dir = Path(os.getenv("DATA_DIR", "data/raw"))
    index_path = Path(os.getenv("INDEX_PATH", "data/index"))
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    if not index_path.is_absolute():
        index_path = ROOT / index_path
    return Settings(
        api_key=api_key,
        chat_model=os.getenv("COHERE_CHAT_MODEL", "command-a-03-2025"),
        embed_model=os.getenv("COHERE_EMBED_MODEL", "embed-english-v3.0"),
        data_dir=data_dir,
        index_path=index_path,
        top_k=int(os.getenv("TOP_K", "5")),
        retrieve_k=int(os.getenv("RETRIEVE_K", "20")),
        rerank_model=os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5"),
    )
