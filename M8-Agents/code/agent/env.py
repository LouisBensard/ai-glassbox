"""Configuration: the API key and the model setting, from the environment or a .env file.

The key is never asked for, printed, or written anywhere. If it is missing, make_model()
says so plainly and falls back to the scripted model, so every command still runs.

    cp .env.example .env      then put your key in .env (it is in .gitignore)
    AGENT_MODEL=claude-haiku-5-5 python -m agent.loop --task T1      (iterate cheaply)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5-5"
REPO_ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: str | Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into the environment, without overriding anything
    already set there. Blank lines and lines starting with # are ignored."""
    p = Path(path) if path else REPO_ROOT / ".env"
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def get_api_key() -> str | None:
    load_dotenv()
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return key if key and not key.startswith("sk-ant-your") else None


def model_setting(name: str | None) -> str:
    load_dotenv()
    return name or os.environ.get("AGENT_MODEL") or DEFAULT_MODEL


def make_model(name: str | None = None, p_wrong: float = 0.0, seed: int = 0, strict: bool = False,
               cache: bool = True, quiet: bool = False):
    """The model to run: 'scripted', or a hosted model id. A hosted model with no key falls
    back to the scripted model, with a message saying so."""
    from agent.models import AnthropicModel
    from agent.scripted import ScriptedModel
    name = model_setting(name)
    if name == "scripted":
        return ScriptedModel(p_wrong=p_wrong, seed=seed)
    key = get_api_key()
    if key is None:
        if not quiet:
            print(f"ANTHROPIC_API_KEY is not set (environment or .env), so {name} cannot be called; "
                  "using the scripted model instead.", file=sys.stderr)
        return ScriptedModel(p_wrong=p_wrong, seed=seed)
    return AnthropicModel(name, api_key=key, strict=strict, cache=cache,
                          base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"))
