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
    # Per-call ceilings, not a total-request budget -- a single multi-tool
    # query (e.g. "RFM for guests from Canada") chains a search_guests call
    # plus one get_guest_profile per guest found, each independently allowed
    # up to this long, so real total latency is a multiple of this number,
    # not this number itself. Observed live: one search_guests call alone
    # took ~30s, and a full Canada-rollup query took ~65s end to end.
    tool_call_timeout_seconds: int = 60
    llm_timeout_seconds: int = 60

    class Config:
        env_file = ".env"


@lru_cache
def get_settings() -> Settings:
    return Settings()
