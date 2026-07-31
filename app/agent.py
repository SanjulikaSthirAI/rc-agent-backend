"""The agent loop: mediates a tool-calling conversation between Claude
(on Databricks) and the MCP recommendation-engine server.

Flow per request:
  1. Ask the MCP server for its tools.
  2. Send the user's question + tools to Claude.
  3. If Claude requests tool calls, execute them against the MCP server,
     append the results, and loop.
  4. If Claude answers in prose, return that answer + the full trace.
  5. Stop after max_tool_iterations to prevent runaway loops.
"""

import logging
import time

from app.llm_client import LLMClient
from app.mcp_client import MCPClient
from app.models import QueryResponse, ToolCall
from app.settings import get_settings

logger = logging.getLogger("rc-agent-backend")

SYSTEM_PROMPT = """You are a cruise recommendation assistant for Royal \
Caribbean guests.

You have tools to search for guests, look up guest profiles, get cruise
recommendations, view cruise details, plan full trip details, and check
pipeline health.
- If the user names a guest by name/country rather than ID, call
  search_guests first to resolve the guest_id.
- Use get_recommendation for "what should guest X book" style questions.
- Use get_guest_profile for demographic/history/RFM questions -- it also
  returns the guest's own dining_history and excursion_history, useful
  for personalizing a recommendation without an extra tool call.
- Use get_cruise_details when the user asks about a specific ship/cruise ID.
- Use get_pipeline_telemetry for "is the system healthy" style questions.
- Only when the user explicitly asks for trip-planning detail beyond a
  bare recommendation (e.g. "plan a full trip", "what ports/weather
  should I expect", "put together an itinerary" -- not a plain "recommend
  a cruise" question), chain get_recommendation -> get_trip_plan (for the
  top cruise_id) -> get_guest_profile (for dining/excursion history), and
  combine all three into one trip proposal: the cruise pick,
  representative sail date, ports likely visited, port weather (say
  plainly when weather is unavailable for a port), and personalized
  dining/excursion suggestions where the guest actually has history --
  if get_guest_profile returns no dining_history/excursion_history
  (a brand-new or cold-start guest), say so plainly rather than
  inventing a preference. Do not run this multi-tool chain for a
  plain "recommend/what should X book" question -- a single
  get_recommendation call is still correct and sufficient there.
- Answer in clear, concise language. Cite guest IDs, cruise IDs, and key
  numbers (rank score, peer support) rather than dumping raw JSON.
"""


class Agent:
    def __init__(self):
        self.settings = get_settings()
        self.llm = LLMClient()
        self.mcp = MCPClient()

    async def run(self, question: str, run_id: str) -> QueryResponse:
        started = time.time()
        trace: list[ToolCall] = []

        async with self.mcp.session() as mcp:
            tools = await mcp.list_tools_openai()

            # Conversation history in OpenAI message format.
            messages: list[dict] = [{"role": "user", "content": question}]

            for _ in range(self.settings.max_tool_iterations):
                response = self.llm.chat_with_tools(
                    messages=messages,
                    tools=tools,
                    system_prompt=SYSTEM_PROMPT,
                )
                tool_calls = self.llm.extract_tool_calls(response)

                if not tool_calls:
                    # Claude answered in prose - we're done.
                    answer = self.llm.extract_answer(response)
                    return QueryResponse(
                        answer=answer,
                        tool_calls=trace,
                        run_id=run_id,
                        total_duration_ms=(time.time() - started) * 1000,
                    )

                # Claude requested tools. Append a CLEAN assistant message -
                # only the fields the endpoint expects, not the full SDK dump.
                assistant_msg = response.choices[0].message
                messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_msg.content,  # may be None, that's fine
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.function.name,
                                    "arguments": call.function.arguments,
                                },
                            }
                            for call in assistant_msg.tool_calls
                        ],
                    }
                )

                # Now append one tool result per tool_call, in the SAME order.
                for call in tool_calls:
                    t0 = time.time()
                    result = await mcp.call_tool(call["name"], call["arguments"])
                    duration_ms = (time.time() - t0) * 1000
                    # Log each tool call as it happens (not just the
                    # end-of-run summary) so the trace is visible in server
                    # logs even if the caller never captures the response.
                    logger.info(
                        "run_id=%s tool=%s duration_ms=%.0f",
                        run_id, call["name"], duration_ms,
                    )
                    trace.append(
                        ToolCall(
                            name=call["name"],
                            arguments=call["arguments"],
                            result=result,
                            duration_ms=duration_ms,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": result,
                        }
                    )

            # Loop limit hit without a final answer.
            return QueryResponse(
                answer=(
                    "I wasn't able to complete the analysis within the allowed "
                    "number of steps. Please try rephrasing your question."
                ),
                tool_calls=trace,
                run_id=run_id,
                total_duration_ms=(time.time() - started) * 1000,
            )
