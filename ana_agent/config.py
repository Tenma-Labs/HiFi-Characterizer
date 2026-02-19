# ana_agent/config.py
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Optional local-dev convenience: load .env into environment variables
# python-dotenv docs: https://pypi.org/project/python-dotenv/ :contentReference[oaicite:3]{index=3}
try:
    from dotenv import load_dotenv  # type: ignore
except Exception:  # pragma: no cover
    load_dotenv = None


def _load_env_if_present() -> None:
    """Load .env if python-dotenv is installed and a .env file exists."""
    if load_dotenv is None:
        return
    # Load from current working directory by default
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)


def _env(name: str, default: str | None = None) -> str | None:
    val = os.getenv(name)
    if val is None:
        return default
    val = val.strip()
    return val if val else default


def require_env(name: str) -> str:
    val = _env(name)
    if not val:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            f"Set it in your shell or in a .env file."
        )
    return val


@dataclass(frozen=True)
class Settings:
    # --- Project paths ---
    repo_root: Path
    data_dir: Path
    logs_dir: Path
    specs_dir: Path

    # Source-of-truth behavior/character specs (the files you uploaded)
    behavior_file: Path
    character_file: Path

    # --- LLM ---
    openai_api_key: str | None
    openai_model: str
    temperature: float

    # --- RAG (optional) ---
    use_rag: bool
    chroma_persist_dir: Path
    chroma_collection: str
    retrieval_k: int

    # --- Session ---
    max_history_turns: int


def load_settings() -> Settings:
    _load_env_if_present()

    repo_root = Path(__file__).resolve().parents[1]
    data_dir = Path(_env("ANA_DATA_DIR", str(repo_root / "data")))
    logs_dir = Path(_env("ANA_LOGS_DIR", str(data_dir / "session_logs")))
    specs_dir = Path(_env("ANA_SPECS_DIR", str(data_dir / "specs")))

    behavior_file = Path(_env("ANA_BEHAVIOR_FILE", str(specs_dir / "behavior.txt")))
    character_file = Path(_env("ANA_CHARACTER_FILE", str(specs_dir / "character.txt")))

    # LLM settings
    openai_api_key = _env("OPENAI_API_KEY")  # allow None for offline/dev
    openai_model = _env("OPENAI_MODEL", "gpt-4o-mini") or "gpt-4o-mini"
    temperature = float(_env("ANA_TEMPERATURE", "0.7") or "0.7")

    # RAG settings
    use_rag = (_env("ANA_USE_RAG", "0") or "0").lower() in {"1", "true", "yes", "y"}
    chroma_persist_dir = Path(_env("ANA_CHROMA_DIR", str(data_dir / "chroma_content")))
    chroma_collection = _env("ANA_CHROMA_COLLECTION", "ana_content") or "ana_content"
    retrieval_k = int(_env("ANA_RETRIEVAL_K", "4") or "4")

    max_history_turns = int(_env("ANA_MAX_HISTORY_TURNS", "12") or "12")

    # Ensure directories exist (safe no-op if already present)
    logs_dir.mkdir(parents=True, exist_ok=True)
    specs_dir.mkdir(parents=True, exist_ok=True)
    if use_rag:
        chroma_persist_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        repo_root=repo_root,
        data_dir=data_dir,
        logs_dir=logs_dir,
        specs_dir=specs_dir,
        behavior_file=behavior_file,
        character_file=character_file,
        openai_api_key=openai_api_key,
        openai_model=openai_model,
        temperature=temperature,
        use_rag=use_rag,
        chroma_persist_dir=chroma_persist_dir,
        chroma_collection=chroma_collection,
        retrieval_k=retrieval_k,
        max_history_turns=max_history_turns,
    )
