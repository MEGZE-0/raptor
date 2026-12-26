"""One-connect harness exporter for external coding agents and OpenAI-compatible clients.

Stdlib only. Generates and safely applies configuration for Hermes, Claude Code,
Codex, Cline, Roo Code, Continue, OpenCode, and generic OpenAI-compatible agents.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

TARGET_ALIASES: dict[str, str] = {
    "colix": "codex",
    "agent": "openai",
}

TARGETS: dict[str, dict[str, Any]] = {
    "hermes": {
        "label": "Hermes Agent",
        "format": "yaml",
        "global_path": "~/.hermes/config.yaml",
        "project_path": ".hermes/config.yaml",
        "aliases": [],
        "description": "Hermes Agent custom OpenAI-compatible endpoint",
    },
    "claude-code": {
        "label": "Claude Code",
        "format": "json",
        "global_path": "~/.claude/settings.json",
        "project_path": ".claude/settings.json",
        "aliases": [],
        "description": "Claude Code settings.json with local Anthropic/OpenAI bridge env",
    },
    "codex": {
        "label": "OpenAI Codex CLI",
        "format": "toml",
        "global_path": "~/.codex/config.toml",
        "project_path": ".codex/config.toml",
        "aliases": ["colix"],
        "description": "Codex CLI config.toml with [model_providers.raptor]",
    },
    "cline": {
        "label": "Cline",
        "format": "json",
        "global_path": "~/.cline/settings.json",
        "project_path": ".cline/settings.json",
        "aliases": [],
        "description": "Cline OpenAI-compatible provider configuration",
    },
    "roo-code": {
        "label": "Roo Code",
        "format": "json",
        "global_path": "~/.roo-code/settings.json",
        "project_path": ".roo/settings.json",
        "aliases": [],
        "description": "Roo Code OpenAI-compatible provider configuration",
    },
    "continue": {
        "label": "Continue.dev",
        "format": "json",
        "global_path": "~/.continue/config.json",
        "project_path": ".continue/config.json",
        "aliases": [],
        "description": "Continue config.json model entry",
    },
    "opencode": {
        "label": "OpenCode",
        "format": "json",
        "global_path": "~/.config/opencode/opencode.json",
        "project_path": "opencode.json",
        "aliases": [],
        "description": "OpenCode provider configuration",
    },
    "openai": {
        "label": "Generic OpenAI-Compatible Agent",
        "format": "env",
        "global_path": "~/.raptor/openai.env",
        "project_path": ".env.raptor",
        "aliases": ["agent"],
        "description": "Standard OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL env file",
    },
}


def resolve_target(target: str) -> str | None:
    t = (target or "").strip().lower()
    if t in TARGETS:
        return t
    return TARGET_ALIASES.get(t)


def list_targets() -> list[dict[str, Any]]:
    """Return metadata for all supported connection targets."""
    return [
        {
            "name": name,
            "label": spec["label"],
            "format": spec["format"],
            "global_path": spec["global_path"],
            "project_path": spec["project_path"],
            "aliases": list(spec["aliases"]),
            "description": spec["description"],
        }
        for name, spec in TARGETS.items()
    ]


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return default


def _target_path(spec: dict[str, Any], project: bool) -> Path:
    raw = spec["project_path"] if project else spec["global_path"]
    if project:
        return (Path.cwd() / raw).resolve()
    return Path(raw).expanduser().resolve()


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif isinstance(v, list) and isinstance(out.get(k), list):
            merged = list(out[k])
            for item in v:
                if item not in merged:
                    merged.append(item)
            out[k] = merged
        else:
            out[k] = v
    return out


def _build_payload(canon: str, base_url: str, root_url: str, model_name: str) -> tuple[Any, dict[str, str], str]:
    common_env = {
        "OPENAI_BASE_URL": base_url,
        "OPENAI_API_KEY": "raptor-local",
        "OPENAI_MODEL": model_name,
    }
    if canon == "hermes":
        content = (
            "model:\n"
            "  provider: custom\n"
            f"  base_url: {base_url}\n"
            f"  default: {model_name}\n"
            "  api_key: raptor-local\n"
        )
        return content, common_env, f"Run `hermes` with model `{model_name}` via `{base_url}`."

    if canon == "claude-code":
        env = {
            **common_env,
            "ANTHROPIC_BASE_URL": root_url,
            "ANTHROPIC_AUTH_TOKEN": "raptor-local",
            "ANTHROPIC_MODEL": model_name,
        }
        data = {
            "env": {
                "ANTHROPIC_BASE_URL": root_url,
                "ANTHROPIC_AUTH_TOKEN": "raptor-local",
                "ANTHROPIC_MODEL": model_name,
            },
            "model": model_name,
        }
        return data, env, f"Start `claude` with local endpoint `{root_url}` and model `{model_name}`."

    if canon == "codex":
        content = (
            'model_provider = "raptor"\n'
            f'model = "{model_name}"\n\n'
            "[model_providers.raptor]\n"
            'name = "RAPTOR Local"\n'
            f'base_url = "{base_url}"\n'
            'wire_api = "chat"\n'
        )
        return content, common_env, f"Run `codex` using `[model_providers.raptor]` at `{base_url}`."

    if canon == "cline":
        data = {
            "apiProvider": "openai",
            "openAiBaseUrl": base_url,
            "openAiApiKey": "raptor-local",
            "openAiModelId": model_name,
        }
        return data, common_env, f"Open Cline settings and select the OpenAI-compatible model `{model_name}`."

    if canon == "roo-code":
        data = {
            "apiProvider": "openai",
            "openAiBaseUrl": base_url,
            "openAiApiKey": "raptor-local",
            "openAiModelId": model_name,
        }
        return data, common_env, f"Open Roo Code settings and select `{model_name}` at `{base_url}`."

    if canon == "continue":
        data = {
            "models": [
                {
                    "title": f"RAPTOR ({model_name})",
                    "provider": "openai",
                    "model": model_name,
                    "apiBase": base_url,
                    "apiKey": "raptor-local",
                }
            ]
        }
        return data, common_env, f"Select `RAPTOR ({model_name})` in Continue."

    if canon == "opencode":
        data = {
            "provider": {
                "raptor": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "RAPTOR Local",
                    "options": {"baseURL": base_url, "apiKey": "raptor-local"},
                    "models": {model_name: {"name": model_name}},
                }
            },
            "model": f"raptor/{model_name}",
        }
        return data, common_env, f"Run `opencode` with model `raptor/{model_name}`."

    # openai / agent
    content = (
        f"OPENAI_BASE_URL={base_url}\n"
        "OPENAI_API_KEY=raptor-local\n"
        f"OPENAI_MODEL={model_name}\n"
    )
    return content, common_env, f"Source the env file or export `OPENAI_BASE_URL={base_url}`."


def build_connection(target: str, cfg: Any = None, *, model: str | None = None,
                     port: int | None = None, project: bool = False) -> dict[str, Any]:
    """Build connection configuration for `target` without writing to disk."""
    canon = resolve_target(target)
    if canon is None:
        return {"ok": False, "error": f"unknown target: {target}"}

    spec = TARGETS[canon]
    host = str(_cfg_get(cfg, "host", "127.0.0.1") or "127.0.0.1")
    eff_port = int(port or _cfg_get(cfg, "port", 8080) or 8080)
    eff_model = str(model or _cfg_get(cfg, "model", "") or "local")
    root_url = f"http://{host}:{eff_port}"
    base_url = f"{root_url}/v1"

    raw_payload, env, instructions = _build_payload(canon, base_url, root_url, eff_model)
    cfg_path = _target_path(spec, project=project)
    fmt = spec["format"]
    content = json.dumps(raw_payload, indent=2) + "\n" if fmt == "json" else str(raw_payload)

    return {
        "ok": True,
        "target": canon,
        "config_path": str(cfg_path),
        "format": fmt,
        "content": content,
        "data": raw_payload if fmt == "json" else None,
        "env": env,
        "instructions": instructions,
    }


def apply_connection(target: str, cfg: Any = None, *, model: str | None = None,
                     port: int | None = None, project: bool = False) -> dict[str, Any]:
    """Backup any existing target config to `.raptor.bak` and write/merge the new config."""
    built = build_connection(target, cfg, model=model, port=port, project=project)
    if not built.get("ok"):
        return built

    cfg_path = Path(built["config_path"])
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path: str | None = None

    if cfg_path.exists():
        bak = Path(str(cfg_path) + ".raptor.bak")
        shutil.copy2(cfg_path, bak)
        backup_path = str(bak)

    content_to_write = built["content"]
    if built["format"] == "json" and isinstance(built.get("data"), dict) and cfg_path.exists():
        try:
            existing = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                merged = _deep_merge(existing, built["data"])
                content_to_write = json.dumps(merged, indent=2) + "\n"
        except (OSError, ValueError):
            pass

    tmp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
    tmp.write_text(content_to_write, encoding="utf-8")
    os.replace(tmp, cfg_path)

    return {
        "ok": True,
        "target": built["target"],
        "config_path": str(cfg_path),
        "backup_path": backup_path,
        "format": built["format"],
        "content": content_to_write,
        "env": built["env"],
        "instructions": built["instructions"],
    }
