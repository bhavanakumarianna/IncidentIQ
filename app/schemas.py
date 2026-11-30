"""
schemas.py - The shape of data going in and out of the API.

Pydantic checks every request automatically: if a client sends bad data,
FastAPI returns a 422 error before our code even runs.
"""

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """Body of POST /incidents/analyze."""

    logs: str = Field(
        ...,
        min_length=1,
        max_length=100_000,
        description="Raw log lines from the incident.",
    )
    service: str | None = Field(
        default=None,
        max_length=200,
        description="Optional: name of the affected service.",
    )
    description: str | None = Field(
        default=None,
        max_length=2_000,
        description="Optional: short human description of what is going wrong.",
    )


class AnalyzeResponse(BaseModel):
    """What the agent returns: root cause, evidence, and fix steps."""

    root_cause: str = Field(description="Most likely root cause of the incident.")
    evidence: list[str] = Field(
        description="Log lines and facts that support the root cause."
    )
    fix_steps: list[str] = Field(description="Ordered steps to fix the incident.")
    similar_incidents: list[str] = Field(
        description="IDs of past incidents the agent found relevant (e.g. INC-001)."
    )


class HealthResponse(BaseModel):
    """Body of GET /health."""

    status: str
    incidents_indexed: int
