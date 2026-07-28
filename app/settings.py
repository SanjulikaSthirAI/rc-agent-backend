"""Application settings."""

from functools import lru_cache

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # --- Databricks ---
    databricks_host: str
    databricks_token: str
    databricks_endpoint: str = "databricks-claude-haiku-4-5"

    # --- MCP server ---
    mcp_server_url: str = "http://localhost:8080/mcp"

    # --- Agent loop safety ---
    max_tool_iterations: int = 8
    tool_call_timeout_seconds: int = 30
    llm_timeout_seconds: int = 30

    class Config:
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    return Settings()
