from __future__ import annotations

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent


def load_prompt(prompt_version: str) -> tuple[str, str]:
    """Load a versioned prompt file from prompts/ and return (text, prompt_version)."""
    filename = prompt_version if prompt_version.endswith(".txt") else f"{prompt_version}.txt"
    path = PROMPTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    version_name = path.stem
    return path.read_text(encoding="utf-8"), version_name
