"""
agent.py - The AI agent: a loop between Claude and our tools.

The loop:
1. Send Claude the incident (logs + context) and the list of tools.
2. If Claude replies with tool calls (stop_reason == "tool_use"), run them
   and send the results back.
3. Repeat until Claude gives its final answer (stop_reason == "end_turn").
4. The final answer is forced into our JSON shape with structured outputs
   (output_config.format), so it always parses into AnalyzeResponse.

A step limit stops the loop if Claude keeps calling tools forever.
"""

import json
import logging

from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.tools import IncidentToolbox

logger = logging.getLogger(__name__)

# Instructions that shape how Claude investigates.
SYSTEM_PROMPT = """You are IncidentIQ, a senior site reliability engineer who \
diagnoses production incidents.

You are given logs from a new incident. Investigate with your tools:
- analyze_logs: get structured facts from the logs (error counts, signals).
- search_similar_incidents: find similar resolved incidents. Past incidents \
are hints, not answers; only rely on one if the current logs support it.
- suggest_runbook: get the standard remediation steps for the category you \
believe fits.

Then give your final answer:
- root_cause: the single most likely root cause, stated specifically. If the \
logs are not enough to be sure, say what is most likely and what is uncertain.
- evidence: concrete facts that support the root cause, quoting log lines \
where possible. Do not invent log lines.
- fix_steps: ordered, actionable steps, adapted from the runbook to this \
incident. Put immediate mitigation first.
- similar_incidents: IDs of past incidents that actually informed your \
answer (empty list if none did)."""

# JSON schema for the final answer. Must match AnalyzeResponse in schemas.py.
FINAL_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "root_cause": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
        "fix_steps": {"type": "array", "items": {"type": "string"}},
        "similar_incidents": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["root_cause", "evidence", "fix_steps", "similar_incidents"],
    "additionalProperties": False,
}

# Beta flag that enables server-side fallbacks: if Claude declines a request
# for safety reasons, the API retries it on a fallback model automatically.
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AgentError(Exception):
    """Raised when the agent can't produce an answer."""


def build_user_message(request: AnalyzeRequest) -> str:
    """Put the incident details into one message, with clear sections."""
    parts = []
    if request.service:
        parts.append(f"<service>{request.service}</service>")
    if request.description:
        parts.append(f"<description>{request.description}</description>")
    parts.append(f"<logs>\n{request.logs}\n</logs>")
    parts.append("Investigate this incident and return the root cause, evidence, and fix steps.")
    return "\n\n".join(parts)


class IncidentAgent:
    """Runs the Claude tool-calling loop for one incident at a time."""

    def __init__(self, client, toolbox: IncidentToolbox, model: str, max_steps: int = 8):
        # `client` is an anthropic.Anthropic instance (tests pass a fake one).
        self.client = client
        self.toolbox = toolbox
        self.model = model
        self.max_steps = max_steps

    def analyze(self, request: AnalyzeRequest) -> AnalyzeResponse:
        """Investigate one incident and return the structured result."""
        messages = [{"role": "user", "content": build_user_message(request)}]

        for step in range(1, self.max_steps + 1):
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=self.toolbox.definitions,
                messages=messages,
                thinking={"type": "adaptive"},  # Claude decides how much to think
                output_config={
                    "effort": "medium",
                    "format": {"type": "json_schema", "schema": FINAL_ANSWER_SCHEMA},
                },
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
            logger.info("Agent step %d: stop_reason=%s", step, response.stop_reason)

            # Claude declined to answer (safety classifier).
            if response.stop_reason == "refusal":
                raise AgentError("Claude declined to analyze this incident.")

            # Answer got cut off: the JSON would be incomplete.
            if response.stop_reason == "max_tokens":
                raise AgentError("Claude's response hit the token limit.")

            # Always keep Claude's full reply (including thinking blocks)
            # in the history, so the next request has full context.
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                messages.append({"role": "user", "content": self._run_tools(response, request.logs)})
                continue

            # Final answer: the text block is guaranteed to be our JSON schema.
            return self._parse_final_answer(response)

        raise AgentError(f"Agent did not finish within {self.max_steps} steps.")

    def _run_tools(self, response, logs: str) -> list[dict]:
        """Run every tool Claude asked for and return all results together."""
        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            logger.info("Tool call: %s %s", block.name, block.input)
            try:
                output = self.toolbox.run(block.name, block.input, logs)
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output)}
                )
            except Exception as exc:  # Report the failure to Claude instead of crashing.
                logger.warning("Tool %s failed: %s", block.name, exc)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": f"Error: {exc}",
                        "is_error": True,
                    }
                )
        return results

    @staticmethod
    def _parse_final_answer(response) -> AnalyzeResponse:
        """Turn Claude's final JSON text into an AnalyzeResponse."""
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise AgentError("Claude finished without a final answer.")
        try:
            return AnalyzeResponse.model_validate_json(text)
        except ValueError as exc:
            raise AgentError(f"Claude's final answer was not valid JSON: {exc}") from exc
