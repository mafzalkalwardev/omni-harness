"""Type-safe configuration management for Omni-Harness."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    moonshot_api_key: SecretStr = Field(default=SecretStr(""))
    kimi_model: str = Field(default="kimi-k3")
    kimi_base_url: str = Field(default="https://moonshot.ai")

    opencode_server_url: str = Field(default="http://127.0.0.1:4096")
    opencode_server_password: SecretStr = Field(default=SecretStr(""))
    opencode_server_username: str = Field(default="opencode")

    browser_headless: bool = Field(default=True)
    browser_profile_dir: Path = Field(default=Path(".browser_profile"))

    require_approval: bool = Field(default=True)
    harness_db_path: Path = Field(default=Path(".harness_state.db"))
    artifacts_dir: Path = Field(default=Path(".artifacts"))
    mcp_config_path: Path = Field(default=Path("mcp_servers.json"))
    workspace_dir: Path = Field(default=Path("."))

    max_iterations: int = Field(default=25, ge=1, le=200)
    tool_output_max_chars: int = Field(default=12000, ge=500)
    compaction_message_threshold: int = Field(default=24, ge=6)
    request_timeout_seconds: float = Field(default=120.0, gt=0)

    def has_moonshot_key(self) -> bool:
        """Return True when a non-empty Moonshot API key is configured."""
        val = self.moonshot_api_key.get_secret_value().strip()
        return bool(val and val != "your_moonshot_api_key_here")

    def resolved_workspace_dir(self) -> Path:
        """Return the resolved absolute workspace directory."""
        return self.workspace_dir.resolve()


def get_settings() -> Settings:
    """Instantiate and return application settings."""
    return Settings()
