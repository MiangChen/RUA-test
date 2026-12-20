"""Read-only loader for CC Switch (~/.cc-switch/cc-switch.db) model provider configs.

Never prints or serializes API keys to HTTP responses or logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import sqlite3
import tomllib
from urllib.parse import urlparse


DEFAULT_CCS_DB = Path.home() / ".cc-switch" / "cc-switch.db"


@dataclass(frozen=True)
class CCSProvider:
    id: str
    app_type: str
    name: str
    api_format: str  # "openai-responses" | "anthropic-messages" | "openai-chat"
    base_url: str
    api_key: str
    model: str
    models: tuple[str, ...] = ()
    headers: dict[str, str] = field(default_factory=dict)
    is_current: bool = False

    def public_dict(self) -> dict:
        """Safe metadata for Web UI dropdown (strictly excludes api_key & secret headers)."""
        host = urlparse(self.base_url).netloc if self.base_url else ""
        return {
            "id": self.id,
            "app_type": self.app_type,
            "name": self.name,
            "api_format": self.api_format,
            "base_host": host,
            "model": self.model,
            "models": list(self.models),
            "is_current": self.is_current,
            "configured": bool(self.base_url and self.api_key and self.model),
        }


def _parse_codex(pid: str, name: str, is_current: bool, cfg: dict) -> CCSProvider | None:
    auth = cfg.get("auth") if isinstance(cfg.get("auth"), dict) else {}
    api_key = str(auth.get("OPENAI_API_KEY") or "").strip()
    toml_str = cfg.get("config")
    if not isinstance(toml_str, str) or not toml_str.strip():
        return None
    try:
        parsed = tomllib.loads(toml_str)
    except Exception:
        return None
    model = str(parsed.get("model") or "").strip()
    mp_name = parsed.get("model_provider")
    mps = parsed.get("model_providers") if isinstance(parsed.get("model_providers"), dict) else {}
    mp = mps.get(mp_name, {}) if isinstance(mp_name, str) else {}
    base_url = str(mp.get("base_url") or "").strip().rstrip("/")
    wire_api = str(mp.get("wire_api") or "responses").strip().lower()
    api_format = "openai-responses" if "response" in wire_api else "openai-chat"
    raw_headers = mp.get("http_headers") if isinstance(mp.get("http_headers"), dict) else {}
    headers = {str(k): str(v) for k, v in raw_headers.items()}
    if not (base_url and api_key and model):
        return None
    return CCSProvider(
        id=f"codex:{pid}",
        app_type="codex",
        name=name,
        api_format=api_format,
        base_url=base_url,
        api_key=api_key,
        model=model,
        models=(model,),
        headers=headers,
        is_current=is_current,
    )


def _parse_claude(pid: str, name: str, is_current: bool, cfg: dict) -> CCSProvider | None:
    env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    api_key = str(env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_API_KEY") or "").strip()
    base_url = str(env.get("ANTHROPIC_BASE_URL") or "").strip().rstrip("/")
    model = str(
        env.get("ANTHROPIC_MODEL")
        or env.get("ANTHROPIC_DEFAULT_SONNET_MODEL")
        or env.get("ANTHROPIC_DEFAULT_OPUS_MODEL")
        or ""
    ).strip()
    candidates = []
    for k in (
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    ):
        v = str(env.get(k) or "").strip()
        if v and v not in candidates:
            candidates.append(v)
    if not (base_url and api_key and model):
        return None
    return CCSProvider(
        id=f"claude:{pid}",
        app_type="claude",
        name=name,
        api_format="anthropic-messages",
        base_url=base_url,
        api_key=api_key,
        model=model,
        models=tuple(candidates),
        is_current=is_current,
    )


def _parse_openclaw(pid: str, name: str, is_current: bool, cfg: dict) -> CCSProvider | None:
    base_url = str(cfg.get("baseUrl") or "").strip().rstrip("/")
    api_key = str(cfg.get("apiKey") or "").strip()
    api = str(cfg.get("api") or "anthropic-messages").strip().lower()
    raw_models = cfg.get("models") if isinstance(cfg.get("models"), list) else []
    models = tuple(
        str(m.get("id") if isinstance(m, dict) else m).strip()
        for m in raw_models
        if (m.get("id") if isinstance(m, dict) else m)
    )
    model = models[0] if models else ""
    if not (base_url and api_key and model):
        return None
    api_format = "anthropic-messages" if "anthropic" in api else (
        "openai-responses" if "response" in api else "openai-chat"
    )
    return CCSProvider(
        id=f"openclaw:{pid}",
        app_type="openclaw",
        name=name,
        api_format=api_format,
        base_url=base_url,
        api_key=api_key,
        model=model,
        models=models,
        is_current=is_current,
    )


def _parse_dsh(pid: str, name: str, is_current: bool, cfg: dict) -> CCSProvider | None:
    opts = cfg.get("options") if isinstance(cfg.get("options"), dict) else {}
    base_url = str(cfg.get("baseURL") or opts.get("baseURL") or "").strip().rstrip("/")
    api_key = str(opts.get("apiKey") or cfg.get("apiKey") or "").strip()
    if not api_key and cfg.get("apiKeyEnv"):
        api_key = os.environ.get(str(cfg["apiKeyEnv"]), "").strip()
    api = str(cfg.get("api") or "openai-responses").strip().lower()
    raw_models = cfg.get("models")
    if isinstance(raw_models, dict):
        models = tuple(str(k) for k in raw_models.keys())
    elif isinstance(raw_models, list):
        models = tuple(str(m) for m in raw_models)
    else:
        models = ()
    # Prefer vision-capable astra models if present.
    preferred = next((m for m in models if "6.3-astra" in m or "astra" in m), models[0] if models else "")
    raw_headers = opts.get("headers") if isinstance(opts.get("headers"), dict) else {}
    headers = {str(k): str(v) for k, v in raw_headers.items()}
    if not (base_url and api_key and preferred):
        return None
    api_format = "openai-responses" if "response" in api else (
        "anthropic-messages" if "anthropic" in api else "openai-chat"
    )
    return CCSProvider(
        id=f"dsh:{pid}",
        app_type="dsh",
        name=name,
        api_format=api_format,
        base_url=base_url,
        api_key=api_key,
        model=preferred,
        models=models,
        headers=headers,
        is_current=is_current,
    )


def load_ccs_providers(db_path: Path | None = None) -> list[CCSProvider]:
    """Load configured non-Gemini providers from CC Switch SQLite database (read-only)."""
    path = Path(db_path) if db_path else Path(os.environ.get("CCS_DB_PATH", str(DEFAULT_CCS_DB)))
    if not path.exists():
        return []
    parsers = {
        "codex": _parse_codex,
        "claude": _parse_claude,
        "openclaw": _parse_openclaw,
        "dsh": _parse_dsh,
    }
    providers: list[CCSProvider] = []
    uri = f"file:{path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=2.0)
    try:
        rows = conn.execute(
            "SELECT id, app_type, name, is_current, settings_config "
            "FROM providers WHERE app_type IN ('codex','claude','openclaw','dsh') "
            "ORDER BY is_current DESC, sort_index ASC"
        ).fetchall()
    finally:
        conn.close()

    for pid, app_type, name, is_current, raw in rows:
        parser = parsers.get(app_type)
        if not parser or not raw:
            continue
        try:
            cfg = json.loads(raw)
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        item = parser(str(pid), str(name), bool(is_current), cfg)
        if item is not None:
            providers.append(item)
    return providers
