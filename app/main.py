"""
main.py - The FastAPI web app.

Endpoints:
- GET  /health             -> is the service up, and how many incidents are indexed?
- POST /incidents/analyze  -> run the AI agent on submitted logs.

Run locally with:
    uvicorn app.main:app --reload
"""

import logging
from contextlib import asynccontextmanager

import anthropic
from fastapi import FastAPI, HTTPException, Request

from app.agent import AgentError, IncidentAgent
from app.config import get_settings
from app.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse
from app.tools import IncidentToolbox, load_runbooks
from app.vector_store import IncidentVectorStore, SentenceTransformerEmbedder, load_incidents

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("incidentiq")


def build_agent() -> IncidentAgent:
    """Create the real agent: load data, build the FAISS index, create the Claude client."""
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    logger.info("Loading embedding model '%s'...", settings.embedding_model)
    embedder = SentenceTransformerEmbedder(settings.embedding_model)

    incidents = load_incidents(settings.data_dir / "incidents.json")
    store = IncidentVectorStore(incidents, embedder)
    logger.info("Indexed %d past incidents in FAISS", store.size)

    toolbox = IncidentToolbox(store, load_runbooks(settings.data_dir / "runbooks.json"))
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    return IncidentAgent(client, toolbox, settings.claude_model, settings.max_agent_steps)


def create_app(agent: IncidentAgent | None = None) -> FastAPI:
    """Build the FastAPI app.

    Tests pass in a ready-made agent (with fake Claude + fake embeddings).
    In production, agent is None and the real one is built at startup.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once when the server starts: build everything expensive up front.
        app.state.agent = agent or build_agent()
        yield

    app = FastAPI(
        title="IncidentIQ",
        description="AI agent that finds the root cause of incidents from logs.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        """Simple liveness check, also reports the size of the incident index."""
        return HealthResponse(
            status="ok",
            incidents_indexed=request.app.state.agent.toolbox.store.size,
        )

    # A plain `def` (not async) so FastAPI runs it in a thread pool and the
    # slow Claude calls don't block other requests.
    @app.post("/incidents/analyze", response_model=AnalyzeResponse)
    def analyze_incident(body: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        """Run the agent on the submitted logs and return root cause, evidence, fix steps."""
        try:
            return request.app.state.agent.analyze(body)
        except AgentError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except anthropic.RateLimitError as exc:
            raise HTTPException(status_code=429, detail="Claude API rate limit reached, try again shortly.") from exc
        except anthropic.APIConnectionError as exc:
            raise HTTPException(status_code=503, detail="Could not reach the Claude API.") from exc
        except anthropic.APIStatusError as exc:
            logger.error("Claude API error %s: %s", exc.status_code, exc.message)
            raise HTTPException(status_code=502, detail="Claude API returned an error.") from exc

    return app


# The app object uvicorn serves.
app = create_app()
