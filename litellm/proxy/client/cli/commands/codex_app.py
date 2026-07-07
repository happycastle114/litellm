import json
import os
import platform
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import click
import requests
from pydantic import BaseModel, ConfigDict, ValidationError

from .agents import AgentRunError, verify_proxy_key
from .auth import get_stored_api_key, login

CODEX_APP_PROFILE_NAME = "litellm-codex-app"
CODEX_APP_PROVIDER_NAME = "LiteLLM proxy"
CODEX_APP_MODEL_CATALOG = "litellm-codex-app-models.json"
CODEX_APP_RESTORE_STATE = "litellm-codex-app-restore.json"
CODEX_APP_BUNDLE_ID = "com.openai.codex"
CODEX_ROOT_KEYS = ("model", "model_provider", "model_catalog_json")
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
LITELLM_PROXY_API_KEY_ENV = "LITELLM_PROXY_API_KEY"


class CodexAppConfigError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class CodexAppPaths:
    home: Path
    config: Path
    catalog: Path
    restore_state: Path


class ProxyModelEntry(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    id: str


class ProxyModelsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    data: list[ProxyModelEntry]


class CodexRestoreState(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    model: str | None = None
    model_provider: str | None = None
    model_catalog_json: str | None = None


def codex_app_paths(codex_home: str | None = None) -> CodexAppPaths:
    home = Path(codex_home or os.environ.get("CODEX_HOME", "~/.codex")).expanduser()
    return CodexAppPaths(
        home=home,
        config=home / "config.toml",
        catalog=home / CODEX_APP_MODEL_CATALOG,
        restore_state=home / CODEX_APP_RESTORE_STATE,
    )


def _toml_quote(value: str) -> str:
    return json.dumps(value)


def _parse_toml(text: str) -> dict[str, object]:
    if not text.strip():
        return {}
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise CodexAppConfigError(f"Invalid Codex config TOML: {e}") from e
    return dict(parsed)


def _read_text(path: Path) -> str:
    try:
        return path.read_text()
    except FileNotFoundError:
        return ""


def _provider_header(profile_name: str) -> str:
    return f"[model_providers.{profile_name}]"


def _section_range(text: str, header: str) -> tuple[int, int] | None:
    lines = text.splitlines(keepends=True)
    offset = 0
    start: int | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("[") and not stripped.startswith("[["):
            if start is not None:
                return start, offset
            if stripped == header:
                start = offset
        offset += len(line)
    if start is not None:
        return start, len(text)
    return None


def _remove_section(text: str, header: str) -> str:
    section = _section_range(text, header)
    if section is None:
        return text
    start, end = section
    return text[:start] + text[end:]


def _root_range(text: str, key: str) -> tuple[int, int] | None:
    lines = text.splitlines(keepends=True)
    offset = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            return None
        if stripped.startswith(f"{key} ") or stripped.startswith(f"{key}="):
            return offset, offset + len(line)
        offset += len(line)
    return None


def _remove_root_value(text: str, key: str) -> str:
    root = _root_range(text, key)
    if root is None:
        return text
    start, end = root
    return text[:start] + text[end:]


def _set_root_value(text: str, key: str, value: str) -> str:
    line = f"{key} = {_toml_quote(value)}\n"
    root = _root_range(text, key)
    if root is not None:
        start, end = root
        return text[:start] + line + text[end:]

    lines = text.splitlines(keepends=True)
    root_end = len(text)
    offset = 0
    for existing in lines:
        if existing.strip().startswith("["):
            root_end = offset
            break
        offset += len(existing)
    return text[:root_end] + line + text[root_end:]


def _upsert_provider_section(text: str, base_url: str, auth_command: Sequence[str]) -> str:
    auth_lines = ["[model_providers.%s.auth]" % CODEX_APP_PROFILE_NAME]
    auth_lines.append(f"command = {_toml_quote(auth_command[0])}")
    if len(auth_command) > 1:
        args = ", ".join(_toml_quote(arg) for arg in auth_command[1:])
        auth_lines.append(f"args = [{args}]")
    auth_lines.append("timeout_ms = 5000")
    auth_lines.append("refresh_interval_ms = 300000")

    block_lines = [
        _provider_header(CODEX_APP_PROFILE_NAME),
        f"name = {_toml_quote(CODEX_APP_PROVIDER_NAME)}",
        f"base_url = {_toml_quote(base_url.rstrip('/') + '/v1')}",
        'wire_api = "responses"',
        *auth_lines,
        "",
    ]
    text = _remove_section(text, f"[model_providers.{CODEX_APP_PROFILE_NAME}.auth]")
    text = _remove_section(text, _provider_header(CODEX_APP_PROFILE_NAME))
    if text and not text.endswith("\n"):
        text += "\n"
    if text:
        text += "\n"
    return text + "\n".join(block_lines)


def _root_string(config: Mapping[str, object], key: str) -> str | None:
    value = config.get(key)
    return value if isinstance(value, str) else None


def _save_restore_state(paths: CodexAppPaths, text: str) -> None:
    config = _parse_toml(text)
    state = {
        key: _root_string(config, key)
        for key in CODEX_ROOT_KEYS
        if _root_string(config, key) is not None
    }
    paths.home.mkdir(parents=True, exist_ok=True)
    paths.restore_state.write_text(json.dumps(state, indent=2) + "\n")
    paths.restore_state.chmod(0o600)


def _write_with_backup(path: Path, text: str) -> None:
    if path.exists():
        backup = path.with_suffix(path.suffix + ".litellm-codex-app.bak")
        shutil.copy2(path, backup)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _catalog_entry(model: str, priority: int) -> dict[str, object]:
    return {
        "slug": model,
        "display_name": model,
        "description": "LiteLLM proxy model",
        "default_reasoning_level": None,
        "supported_reasoning_levels": [],
        "shell_type": "default",
        "visibility": "list",
        "supported_in_api": True,
        "priority": priority,
        "additional_speed_tiers": [],
        "availability_nux": None,
        "upgrade": None,
        "base_instructions": "You are Codex, a coding agent. You and the user share the same workspace and collaborate to achieve the user's goals.",
        "model_messages": None,
        "supports_reasoning_summaries": False,
        "default_reasoning_summary": "auto",
        "support_verbosity": False,
        "default_verbosity": None,
        "apply_patch_tool_type": None,
        "web_search_tool_type": "text",
        "truncation_policy": {"mode": "bytes", "limit": 10000},
        "supports_parallel_tool_calls": False,
        "supports_image_detail_original": False,
        "context_window": 128000,
        "max_context_window": 128000,
        "auto_compact_token_limit": None,
        "effective_context_window_percent": 95,
        "experimental_supported_tools": [],
        "input_modalities": ["text"],
        "supports_search_tool": False,
    }


def write_model_catalog(path: Path, models: Sequence[str]) -> None:
    if not models:
        raise CodexAppConfigError("Codex App model catalog cannot be empty.")
    entries = [_catalog_entry(model, priority) for priority, model in enumerate(models)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"models": entries}, indent=2) + "\n")


def _dedupe_models(primary: str, models: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for model in [primary, *models]:
        normalized = model.strip()
        key = normalized.removesuffix(":latest")
        if normalized and key not in seen:
            seen.add(key)
            ordered.append(normalized)
    return ordered


def fetch_proxy_models(
    base_url: str,
    api_key: str,
    *,
    get: Callable[..., requests.Response] = requests.get,
) -> list[str]:
    try:
        response = get(
            base_url.rstrip("/") + "/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
    except requests.RequestException as e:
        raise CodexAppConfigError(f"Could not fetch models from LiteLLM proxy: {e}") from e
    if response.status_code in (401, 403):
        raise CodexAppConfigError(
            f"LiteLLM rejected your key while listing models (HTTP {response.status_code})."
        )
    if response.status_code >= 400:
        raise CodexAppConfigError(f"LiteLLM model listing failed with HTTP {response.status_code}.")
    try:
        payload = ProxyModelsResponse.model_validate_json(response.text)
    except ValidationError as e:
        raise CodexAppConfigError(f"LiteLLM model listing returned an invalid model payload: {e}") from e
    return [item.id for item in payload.data]


def _auth_command(base_url: str) -> list[str]:
    executable = shutil.which("lite")
    command = executable or sys.argv[0]
    return [command, "--base-url", base_url.rstrip("/"), "codex-auth-token"]


def configure_codex_app(
    *,
    base_url: str,
    api_key: str,
    model: str | None,
    paths: CodexAppPaths,
    auth_command: Sequence[str] | None = None,
    fetch_models: Callable[[str, str], list[str]] = fetch_proxy_models,
) -> str:
    proxy_models = fetch_models(base_url, api_key)
    selected_model = model.strip() if model else (proxy_models[0] if proxy_models else "")
    if not selected_model:
        raise CodexAppConfigError("No model found. Pass --model or add a model to the LiteLLM proxy.")

    text = _read_text(paths.config)
    _parse_toml(text)
    _save_restore_state(paths, text)

    models = _dedupe_models(selected_model, proxy_models)
    write_model_catalog(paths.catalog, models)

    updated = text
    updated = _remove_root_value(updated, "profile")
    for key in CODEX_ROOT_KEYS:
        updated = _set_root_value(
            updated,
            key,
            {
                "model": selected_model,
                "model_provider": CODEX_APP_PROFILE_NAME,
                "model_catalog_json": str(paths.catalog),
            }[key],
        )
    updated = _upsert_provider_section(updated, base_url, auth_command or _auth_command(base_url))
    parsed = _parse_toml(updated)
    provider_config = parsed.get("model_providers")
    if not isinstance(provider_config, dict) or CODEX_APP_PROFILE_NAME not in provider_config:
        raise CodexAppConfigError("Generated Codex config is missing the LiteLLM provider.")
    _write_with_backup(paths.config, updated)
    return selected_model


def restore_codex_app(paths: CodexAppPaths) -> None:
    text = _read_text(paths.config)
    _parse_toml(text)
    for key in (*CODEX_ROOT_KEYS, "profile"):
        text = _remove_root_value(text, key)
    text = _remove_section(text, f"[model_providers.{CODEX_APP_PROFILE_NAME}.auth]")
    text = _remove_section(text, _provider_header(CODEX_APP_PROFILE_NAME))

    if paths.restore_state.exists():
        try:
            state = CodexRestoreState.model_validate_json(paths.restore_state.read_text())
        except ValidationError as e:
            raise CodexAppConfigError(f"Invalid Codex App restore state: {e}") from e
        for key, value in (
            ("model", state.model),
            ("model_provider", state.model_provider),
            ("model_catalog_json", state.model_catalog_json),
        ):
            if isinstance(value, str):
                text = _set_root_value(text, key, value)
    _parse_toml(text)
    _write_with_backup(paths.config, text)
    paths.restore_state.unlink(missing_ok=True)
    paths.catalog.unlink(missing_ok=True)


def _open_codex_app() -> None:
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["open", "-b", CODEX_APP_BUNDLE_ID], check=False)
        return
    if system == "Windows":
        subprocess.run(["cmd", "/c", "start", "", "codex:"], check=False)
        return
    raise CodexAppConfigError("Codex App launch is only supported on macOS and Windows.")


def _is_interactive() -> bool:
    return sys.stdin.isatty()


def _ctx_value(ctx: click.Context, key: str) -> str | None:
    obj = cast(object, ctx.obj)
    if not isinstance(obj, Mapping):
        return None
    context_values = cast(Mapping[str, object], obj)
    value = context_values.get(key)
    return value if isinstance(value, str) else None


def _resolve_app_api_key(ctx: click.Context) -> str:
    base_url = _ctx_value(ctx, "base_url") or "http://localhost:4000"
    stored_key = get_stored_api_key(expected_base_url=base_url)
    if stored_key:
        return stored_key

    if _ctx_value(ctx, "api_key") and not _is_interactive():
        raise click.ClickException(
            "Codex App needs a stored LiteLLM credential for command-backed auth. "
            "Run `lite login` from a terminal, then retry."
        )

    if _ctx_value(ctx, "api_key"):
        click.echo("Codex App needs a stored LiteLLM credential; starting login...")
    elif not _is_interactive():
        raise click.ClickException(
            "No stored LiteLLM credential found. Run `lite login` from a terminal, then retry."
        )
    else:
        click.echo("No stored LiteLLM credential found; starting login...")
    ctx.invoke(login)
    api_key = get_stored_api_key(expected_base_url=base_url)
    if not api_key:
        raise click.ClickException("Login did not produce a stored LiteLLM key; cannot configure Codex App.")
    return api_key


@click.command(name="codex-auth-token", hidden=True)
@click.pass_context
def codex_auth_token(ctx: click.Context) -> None:
    base_url = _ctx_value(ctx, "base_url") or "http://localhost:4000"
    api_key = get_stored_api_key(expected_base_url=base_url) or _ctx_value(ctx, "api_key")
    if not api_key:
        raise click.ClickException("No LiteLLM key found. Run `lite login`.")
    click.echo(api_key, nl=False)


@click.command(name="codex-app", short_help="Configure Codex App for your LiteLLM proxy")
@click.option("--model", help="Default Codex model. Defaults to the first model returned by the proxy.")
@click.option("--config", "config_only", is_flag=True, help="Configure Codex without opening the app.")
@click.option("--restore", is_flag=True, help="Restore the Codex config captured before LiteLLM setup.")
@click.option("--skip-verify", is_flag=True, help="Skip the pre-configuration key check.")
@click.option("--codex-home", hidden=True, help="Override CODEX_HOME, primarily for tests.")
@click.pass_context
def codex_app(
    ctx: click.Context,
    model: str | None,
    config_only: bool,
    restore: bool,
    skip_verify: bool,
    codex_home: str | None,
) -> None:
    base_url = _ctx_value(ctx, "base_url") or "http://localhost:4000"
    paths = codex_app_paths(codex_home)
    try:
        if restore:
            restore_codex_app(paths)
            click.echo("litellm: Codex App restored to your previous config.")
        else:
            api_key = _resolve_app_api_key(ctx)
            if not skip_verify:
                verify_proxy_key(base_url, api_key)
            selected = configure_codex_app(
                base_url=base_url,
                api_key=api_key,
                model=model,
                paths=paths,
            )
            click.echo(
                f"litellm: configured Codex App for model {selected} through proxy at {base_url.rstrip('/')}"
            )
            click.echo("litellm: restore with `lite codex-app --restore`.")
        if not config_only:
            _open_codex_app()
    except (AgentRunError, CodexAppConfigError) as e:
        raise click.ClickException(str(e)) from e


@click.command(name="claude-desktop", hidden=True)
@click.option("--restore", is_flag=True, help="Show the current Claude Desktop support status.")
def claude_desktop(restore: bool) -> None:
    message = (
        "Claude Desktop is no longer supported by Ollama launch, and LiteLLM will not "
        "write Claude Desktop third-party gateway config from this CLI until Claude "
        "publishes a current stable config contract. Use `lite claude` for Claude Code."
    )
    if restore:
        message += " If you previously used Ollama, run `ollama launch claude-desktop --restore`."
    raise click.ClickException(message)


__all__ = [
    "codex_app",
    "codex_auth_token",
    "claude_desktop",
    "configure_codex_app",
    "restore_codex_app",
    "fetch_proxy_models",
    "write_model_catalog",
]
