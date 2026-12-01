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
    max_total_tokens: int = Field(
        default=0,
        ge=0,
        description="Stop the loop after this many tokens. 0 means unlimited.",
    )
    max_cost_usd: float = Field(
        default=0,
        ge=0,
        description="Stop the loop after this estimated spend. 0 means unlimited.",
    )
    prompt_usd_per_million: float = Field(
        default=0,
        ge=0,
        description="Used when the API response does not include a cost field.",
    )
    completion_usd_per_million: float = Field(
        default=0,
        ge=0,
        description="Used when the API response does not include a cost field.",
    )
    kimi_fallback_models: str = Field(
        default="",
        description="Comma-separated models tried when the primary model is unavailable.",
    )
    worker_max_steps: int = Field(default=6, ge=1, le=30)
    worker_concurrency: int = Field(default=4, ge=1, le=8)
    tool_output_max_chars: int = Field(default=12000, ge=500)
    compaction_message_threshold: int = Field(default=24, ge=6)
    request_timeout_seconds: float = Field(default=120.0, gt=0)

    def fallback_models(self) -> list[str]:
        """Return fallback model ids, excluding blanks and the primary model."""
        names: list[str] = []
        for part in self.kimi_fallback_models.split(","):
            name = part.strip()
            if name and name != self.kimi_model and name not in names:
                names.append(name)
        return names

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
