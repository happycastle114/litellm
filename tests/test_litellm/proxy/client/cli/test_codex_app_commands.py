import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from click.testing import CliRunner

sys.path.insert(0, os.path.abspath("../../.."))

from litellm.proxy.client.cli.commands.codex_app import (
    CODEX_APP_PROFILE_NAME,
    CodexAppConfigError,
    codex_app,
    codex_app_paths,
    configure_codex_app,
    restore_codex_app,
)
from litellm.proxy.client.cli.main import cli

CODEX_APP_MODULE = "litellm.proxy.client.cli.commands.codex_app"


def _fake_fetch_models(_base_url, _api_key):
    return ["coding-fast", "haiku"]


class TestCodexAppConfig:
    def test_configure_writes_root_provider_auth_and_catalog(self, tmp_path):
        paths = codex_app_paths(str(tmp_path / ".codex"))
        paths.home.mkdir(parents=True)
        paths.config.write_text('model = "gpt-5.5"\n\n[projects."/repo"]\ntrust_level = "trusted"\n')

        selected = configure_codex_app(
            base_url="http://localhost:4000/",
            api_key="sk-key",
            model="haiku",
            paths=paths,
            auth_command=["lite", "--base-url", "http://localhost:4000", "codex-auth-token"],
            fetch_models=_fake_fetch_models,
        )

        assert selected == "haiku"
        content = paths.config.read_text()
        assert 'model = "haiku"' in content
        assert f'model_provider = "{CODEX_APP_PROFILE_NAME}"' in content
        assert f'model_catalog_json = "{paths.catalog}"' in content
        assert f"[model_providers.{CODEX_APP_PROFILE_NAME}]" in content
        assert 'name = "LiteLLM proxy"' in content
        assert 'base_url = "http://localhost:4000/v1"' in content
        assert 'wire_api = "responses"' in content
        assert f"[model_providers.{CODEX_APP_PROFILE_NAME}.auth]" in content
        assert 'command = "lite"' in content
        assert '[projects."/repo"]' in content

        catalog = json.loads(paths.catalog.read_text())
        assert [model["slug"] for model in catalog["models"]] == ["haiku", "coding-fast"]
        restore_state = json.loads(paths.restore_state.read_text())
        assert restore_state == {"model": "gpt-5.5"}

    def test_configure_defaults_to_first_proxy_model(self, tmp_path):
        paths = codex_app_paths(str(tmp_path / ".codex"))

        selected = configure_codex_app(
            base_url="http://localhost:4000",
            api_key="sk-key",
            model=None,
            paths=paths,
            auth_command=["lite", "codex-auth-token"],
            fetch_models=_fake_fetch_models,
        )

        assert selected == "coding-fast"
        catalog = json.loads(paths.catalog.read_text())
        assert [model["slug"] for model in catalog["models"]] == ["coding-fast", "haiku"]

    def test_configure_requires_model_when_proxy_has_none(self, tmp_path):
        paths = codex_app_paths(str(tmp_path / ".codex"))

        try:
            configure_codex_app(
                base_url="http://localhost:4000",
                api_key="sk-key",
                model=None,
                paths=paths,
                auth_command=["lite", "codex-auth-token"],
                fetch_models=lambda _base_url, _api_key: [],
            )
        except CodexAppConfigError as e:
            assert "No model found" in str(e)
        else:
            raise AssertionError("expected CodexAppConfigError")

    def test_restore_reapplies_previous_root_values_and_removes_managed_files(self, tmp_path):
        paths = codex_app_paths(str(tmp_path / ".codex"))
        configure_codex_app(
            base_url="http://localhost:4000",
            api_key="sk-key",
            model="haiku",
            paths=paths,
            auth_command=["lite", "codex-auth-token"],
            fetch_models=_fake_fetch_models,
        )

        restore_codex_app(paths)

        content = paths.config.read_text()
        assert f"[model_providers.{CODEX_APP_PROFILE_NAME}]" not in content
        assert f"[model_providers.{CODEX_APP_PROFILE_NAME}.auth]" not in content
        assert "model_provider" not in content
        assert not paths.catalog.exists()
        assert not paths.restore_state.exists()


class TestCodexAppCommands:
    def setup_method(self):
        self.runner = CliRunner()

    def test_codex_app_command_configures_without_opening(self, tmp_path):
        captured = {}

        def fake_configure(**kwargs):
            captured.update(kwargs)
            return "haiku"

        with (
            patch(f"{CODEX_APP_MODULE}.get_stored_api_key", return_value="sk-key"),
            patch(f"{CODEX_APP_MODULE}.verify_proxy_key"),
            patch(f"{CODEX_APP_MODULE}.configure_codex_app", side_effect=fake_configure),
            patch(f"{CODEX_APP_MODULE}._open_codex_app") as open_app,
        ):
            result = self.runner.invoke(
                codex_app,
                ["--config", "--model", "haiku", "--codex-home", str(tmp_path / ".codex")],
                obj={"base_url": "http://localhost:4000", "api_key": None},
            )

        assert result.exit_code == 0, result.output
        assert captured["model"] == "haiku"
        assert isinstance(captured["paths"].home, Path)
        open_app.assert_not_called()
        assert "configured Codex App for model haiku" in result.output

    def test_codex_auth_token_command_prints_stored_key(self):
        with patch(f"{CODEX_APP_MODULE}.get_stored_api_key", return_value="sk-stored"):
            result = self.runner.invoke(
                cli,
                ["--base-url", "http://localhost:4000", "codex-auth-token"],
            )

        assert result.exit_code == 0, result.output
        assert result.output == "sk-stored"

    def test_claude_desktop_reports_unsupported_current_contract(self):
        result = self.runner.invoke(cli, ["claude-desktop", "--restore"])

        assert result.exit_code != 0
        assert "Claude Desktop is no longer supported by Ollama launch" in result.output
        assert "ollama launch claude-desktop --restore" in result.output
