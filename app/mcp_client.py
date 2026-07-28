"""Client for the MCP recommendation-engine server over streamable HTTP.

This is the only module that knows MCP exists. It exposes two things
the agent needs: the tool definitions (in OpenAI format, ready to hand
to the LLM) and a way to invoke a tool by name.
"""

import asyncio
from contextlib import asynccontextmanager

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

from app.settings import get_settings


class MCPClient:
    """Wraps an MCP session. Use as an async context manager per request."""

    def __init__(self):
        self.settings = get_settings()
        self._session: ClientSession | None = None

    @asynccontextmanager
    async def session(self):
        """Open a session to the MCP server for the duration of a request."""
        url = self.settings.mcp_server_url
        timeout = self.settings.tool_call_timeout_seconds
        async with streamablehttp_client(url) as (read, write, _):
            async with ClientSession(read, write) as session:
                # The handshake is the first network round-trip to the MCP
                # server -- guard it the same as tool calls, otherwise a
                # wedged server hangs the request before any tool is even
                # invoked.
                await asyncio.wait_for(session.initialize(), timeout=timeout)
                self._session = session
                try:
                    yield self
                finally:
                    self._session = None

    async def list_tools_openai(self) -> list[dict]:
        """Return the server's tools in OpenAI function-calling format.

        The MCP tool schema (name, description, inputSchema) maps directly
        onto the OpenAI 'function' shape the Databricks endpoint expects.
        """
        assert self._session is not None, "Call within `async with client.session()`"
        result = await self._session.list_tools()
        tools = []
        for tool in result.tools:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.inputSchema,
                    },
                }
            )
        return tools

    async def call_tool(self, name: str, arguments: dict) -> str:
        """Invoke a tool and return its text result."""
        assert self._session is not None, "Call within `async with client.session()`"
        result = await asyncio.wait_for(
            self._session.call_tool(name, arguments),
            timeout=self.settings.tool_call_timeout_seconds,
        )
        # MCP returns content blocks; concatenate the text ones.
        parts = []
        for block in result.content:
            text = getattr(block, "text", None)
            if text is not None:
                parts.append(text)
        return "\n".join(parts) if parts else "(no text content returned)"
