from typing import Dict, Any, Optional
from src.core.llm_provider import LLMProvider
from src.telemetry.logger import logger
from src.telemetry.metrics import tracker


class Chatbot:
    """
    Simple Chatbot baseline — no tools, no reasoning loop.
    Just sends the user's question directly to the LLM and returns the response.
    Used as a baseline to compare against the ReAct Agent.
    """

    def __init__(self, llm: LLMProvider):
        self.llm = llm
        self.history = []

    def get_system_prompt(self) -> str:
        """Simple system prompt for the chatbot — no tool instructions."""
        return """You are a helpful assistant. Answer the user's question directly and concisely.
If you don't know the answer or need external data, say so honestly.
Do NOT make up specific numbers, prices, or data — only use information from your training data."""

    def chat(self, user_input: str) -> str:
        """
        Send the user's input to the LLM and return the response.
        No tools, no reasoning loop — just direct LLM call.
        """
        logger.log_event("CHATBOT_START", {"input": user_input, "model": self.llm.model_name})

        try:
            result = self.llm.generate(user_input, system_prompt=self.get_system_prompt())
        except Exception as e:
            logger.log_event("CHATBOT_ERROR", {"error": str(e)})
            return f"Error calling LLM: {str(e)}"

        content = result.get("content", "")
        usage = result.get("usage", {})
        latency = result.get("latency_ms", 0)

        # Track metrics
        tracker.track_request(
            provider=result.get("provider", "unknown"),
            model=self.llm.model_name,
            usage=usage,
            latency_ms=latency
        )

        logger.log_event("CHATBOT_END", {
            "response_length": len(content),
            "latency_ms": latency,
            "tokens": usage
        })

        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": content})

        return content
