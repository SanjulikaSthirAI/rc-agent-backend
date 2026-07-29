"""RC Conversational Assistant API.

POST /api/query: a natural-language cruise-recommendation question in, a
natural-language answer out, plus the full tool-call trace for
transparency.

The heavy lifting is in agent.py; this module is just HTTP concerns:
request validation, response shaping, error mapping, and CORS.
"""

import logging
import sys
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent import Agent

logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("rc-agent-backend")

app = FastAPI(title="RC Conversational Assistant API", version="1.0.0")

# CORS: set to the SPA's real origin(s). The wildcard+credentials combo
# is invalid per the CORS spec, so list explicit origins here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_origin_regex=r"https://.*\.(azurecontainerapps\.io|azurestaticapps\.net)",
    allow_credentials=True,
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

# One Agent instance; it holds no per-request state (sessions open per call).
_agent = Agent()


# ---- request / response schemas (API surface) ----

class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class ToolCallOut(BaseModel):
    name: str
    arguments: dict
    result: str
    duration_ms: float


class QueryOut(BaseModel):
    answer: str
    tool_calls: list[ToolCallOut]
    run_id: str
    total_duration_ms: float


# ---- routes ----

@app.get("/health")
def health():
    return {"status": "ok"}


def _unwrap(e: BaseException) -> BaseException:
    """Descend into ExceptionGroups (raised by anyio TaskGroups inside the
    MCP client) to find the real underlying error for classification."""
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return e


@app.post("/api/query", response_model=QueryOut)
async def query(req: QueryIn):
    # Generated here, not inside Agent.run(), so a failure before the run
    # even starts still has an ID to attach to the error response and log
    # line -- a request that fails is exactly the one you need to trace.
    run_id = str(uuid.uuid4())
    logger.info("Query received: run_id=%s question=%s", run_id, req.question[:100])
    try:
        result = await _agent.run(req.question, run_id)
    except HTTPException:
        raise
    except Exception as e:
        # Distinguish the failure classes by inspecting the error. The MCP
        # client runs inside an anyio TaskGroup, so failures - including
        # ones unrelated to MCP, like an LLM connection error - often
        # arrive wrapped in an ExceptionGroup; unwrap before classifying.
        cause = _unwrap(e)
        module = type(cause).__module__ or ""
        name = type(cause).__name__
        msg = str(cause)
        logger.exception("Agent run failed: run_id=%s error=%s", run_id, msg)

        # LLM endpoint errors (auth, rate limit, connection, bad endpoint
        # name) - checked first since both this and an MCP failure can
        # legitimately contain "connect" in their message text; the SDK's
        # module name is a much more reliable discriminator than that.
        if module.startswith("openai") or "APIError" in name:
            raise HTTPException(
                status_code=502,
                detail=f"The language model service returned an error. (request {run_id})",
            )
        # MCP server unreachable (internal ingress down, wrong URL, etc.)
        # or unresponsive (name == "TimeoutError", from the wait_for guards
        # in mcp_client.py) -- both read as "the recommendation service
        # isn't answering" from the caller's point of view.
        if "connect" in msg.lower() or "ConnectError" in name or "httpx" in name.lower() or name == "TimeoutError":
            raise HTTPException(
                status_code=503,
                detail=f"The recommendation service is unavailable. Please try again shortly. (request {run_id})",
            )
        # Anything else
        raise HTTPException(
            status_code=500,
            detail=f"Internal error processing the query. (request {run_id})",
        )

    logger.info(
        "Query answered: run_id=%s tools=%d duration=%.0fms",
        result.run_id, len(result.tool_calls), result.total_duration_ms,
    )
    return QueryOut(
        answer=result.answer,
        tool_calls=[
            ToolCallOut(
                name=tc.name,
                arguments=tc.arguments,
                result=tc.result,
                duration_ms=tc.duration_ms,
            )
            for tc in result.tool_calls
        ],
        run_id=result.run_id,
        total_duration_ms=result.total_duration_ms,
    )
