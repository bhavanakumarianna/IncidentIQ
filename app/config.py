"""
config.py - All settings in one place.

Settings come from environment variables. In local development they are
loaded from a .env file (see .env.example). The API key is NEVER written
in code: it is only read from the environment.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Read variables from .env (if the file exists) into the process environment.
# Variables that are already set (e.g. passed to Docker with -e) win.
load_dotenv()

# Project root folder, used to find the data/ directory.
BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Plain container for configuration values."""

    anthropic_api_key: str
    claude_model: str
    embedding_model: str
    max_agent_steps: int
    data_dir: Path


def get_settings() -> Settings:
    """Build Settings from environment variables, with sensible defaults."""
    return Settings(
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        claude_model=os.getenv("CLAUDE_MODEL", "claude-opus-5-5"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "8")),
        data_dir=Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))),
    )
