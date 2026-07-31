# rc-agent-backend

FastAPI service that answers natural-language cruise-recommendation questions. It's what powers the UI's **MCP mode**: it runs a Claude tool-calling loop (Claude hosted on Databricks, called through an OpenAI-compatible client) over the tools exposed by `mcp-recommendation-engine`, and returns both the answer and the full tool-call trace.

```
UI (AssistantPanel)
    |  POST /api/query {question}
    v
rc-agent-backend  (this repo)
    |  MCP_SERVER_URL
    v
mcp-recommendation-engine
    |  RECOMMENDATION_API_URL
    v
rc-recommendation-lab API
```

## How a query is answered

`app/agent.py`'s `Agent.run()`:
1. Opens an MCP session against `mcp-recommendation-engine` and lists its tools.
2. Sends the question + tool definitions + a system prompt (`SYSTEM_PROMPT` in `agent.py`) to Claude.
3. If Claude requests tool calls, executes each against the MCP server, appends the results to the conversation, and loops (capped at `MAX_TOOL_ITERATIONS`).
4. Once Claude answers in prose, returns `{answer, tool_calls[], run_id, total_duration_ms}` — the tool trace is what the UI renders under "Tools used" for transparency.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{status: "ok"}` |
| `POST /api/query` | Body `{question: str}` (3-2000 chars) -> `{answer, tool_calls: [{name, arguments, result, duration_ms}], run_id, total_duration_ms}` |

Errors are mapped by cause, not just re-raised: a Databricks/LLM failure returns `502`, an unreachable MCP server returns `503` ("recommendation service is unavailable"), anything else `500`. See `_unwrap()`/`query()` in `app/main.py` if you need to add a new failure class.

## Local setup

```
uv sync
cp .env.example .env   # fill in a real DATABRICKS_TOKEN
python -m uvicorn app.main:app --host 0.0.0.0 --port 8090 --reload
```

Sanity check (needs `mcp-recommendation-engine` running on `--http --port 8080` first):
```
curl http://127.0.0.1:8090/health
curl -X POST http://127.0.0.1:8090/api/query -H "Content-Type: application/json" -d "{\"question\":\"Show recommendations for G1002\"}"
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABRICKS_HOST` | *(required)* | Databricks workspace URL serving the Claude endpoint |
| `DATABRICKS_TOKEN` | *(required)* | Databricks auth token — treat as a secret; in Azure this is stored in Key Vault and injected via a Container App secret, never a plain env var |
| `DATABRICKS_ENDPOINT` | `databricks-claude-haiku-4-5` | Which served model to call |
| `MCP_SERVER_URL` | `http://localhost:8080/mcp` | Where `mcp-recommendation-engine` is reachable |
| `MAX_TOOL_ITERATIONS` | `8` | Caps the tool-calling loop so a confused model can't run forever |
| `TOOL_CALL_TIMEOUT_SECONDS` | `30` | Per-tool-call timeout |

See `app/settings.py` for the full `Settings` model.

## Testing

```
uv run pytest -v
uv run ruff check .
```

## Docker / deployment

```
docker build -t rc-agent-backend:latest .
docker run -p 8090:8080 -e DATABRICKS_HOST=... -e DATABRICKS_TOKEN=... -e MCP_SERVER_URL=http://host.docker.internal:8080/mcp rc-agent-backend:latest
```

Deploys as the `api-rc-agent-backend` Azure Container App with **external ingress** (the browser calls this directly) via the `ci-and-deploy` GitHub Actions workflow. In the same Container Apps environment, `mcp-recommendation-engine` is reachable by its short internal name (`http://api-mcp-recommendation-engine/mcp`) — no FQDN or port needed. See `../deployment/deploy_test.sh assistant` to verify the full chain end to end, and `../docs/demo/demo-script-v2.md` for how this service is used in the actual demo walkthrough.

### Azure Setup (one-time)

Assumes the resource group, ACR, and the shared `cae-conversational-bi` Container Apps environment already exist (see root `README.md`'s "Prerequisites"):

```powershell
az containerapp create -g mithupower -n api-rc-agent-backend `
  --environment cae-conversational-bi `
  --image rcrecommendation.azurecr.io/rc-agent-backend:latest `
  --ingress external --target-port 8080 --system-assigned

$MI = az containerapp show -g mithupower -n api-rc-agent-backend --query identity.principalId -o tsv
az role assignment create --assignee-object-id $MI --assignee-principal-type ServicePrincipal `
  --role AcrPull --scope $(az acr show -n rcrecommendation --query id -o tsv)
az containerapp registry set -g mithupower -n api-rc-agent-backend `
  --server rcrecommendation.azurecr.io --identity system

# Store the Databricks token in Key Vault, then reference it as a Container App secret
az keyvault secret set --vault-name key-demo-2025 --name databricks-token --value "<real-token>"
$token = az keyvault secret show --vault-name key-demo-2025 --name databricks-token --query value -o tsv
az containerapp secret set -g mithupower -n api-rc-agent-backend --secrets databricks-token=$token
```

The `DATABRICKS_*`/`MCP_SERVER_URL` environment variables themselves are asserted by CI on every deploy (see `.github/workflows/ci.yml`'s "Reassert env vars" step), not set here as a one-off — this file only covers what genuinely needs doing once.

**Known gap (found 2026-07-30, not yet fixed):** the live `api-rc-agent-backend` Container App still pulls images using the ACR **admin username/password** (`identity: "None"`), not the system-assigned-identity + AcrPull pattern shown above for `mcp-recommendation-engine` — that pattern was never actually applied to this already-existing app. Disabling ACR admin auth (`az acr update --admin-enabled false`) breaks image pulls for this app until it's migrated. Do not disable ACR admin auth again until all 4 Container Apps have been switched to identity-based pull and verified.
