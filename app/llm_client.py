"""Databricks Claude client (tool-calling capable)."""

import json
from typing import Optional

from openai import OpenAI

from app.settings import get_settings


class LLMClient:
    def __init__(self):
        self.settings = get_settings()
        self.client = OpenAI(
            api_key=self.settings.databricks_token,
            base_url=f"{self.settings.databricks_host}/serving-endpoints",
            timeout=self.settings.llm_timeout_seconds,
        )

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        system_prompt: str,
    ):
        """Send a request with tool definitions. Returns the raw response."""
        response = self.client.chat.completions.create(
            model=self.settings.databricks_endpoint,
            messages=[{"role": "system", "content": system_prompt}] + messages,
            tools=tools,
            max_tokens=2048,
            temperature=0.0,
        )
        return response

    def extract_tool_calls(self, response) -> Optional[list[dict]]:
        """Parse tool calls from response. Returns None if no tools requested."""
        message = response.choices[0].message
        if not message.tool_calls:
            return None
        return [
            {
                "id": call.id,
                "name": call.function.name,
                "arguments": json.loads(call.function.arguments),
            }
            for call in message.tool_calls
        ]

    def extract_answer(self, response) -> str:
        """Extract final answer text from response."""
        return response.choices[0].message.content or ""
