"""
Factory for creating LLM provider instances based on configuration.
Reads DEFAULT_PROVIDER and DEFAULT_MODEL from .env to instantiate the right provider.
"""

import os
from typing import Optional
from dotenv import load_dotenv
from src.core.llm_provider import LLMProvider


def create_provider(provider_name: Optional[str] = None, model_name: Optional[str] = None) -> LLMProvider:
    """
    Create an LLM provider based on configuration.
    
    Args:
        provider_name: Override provider ("openai", "google", "local"). 
                       Defaults to DEFAULT_PROVIDER from .env.
        model_name: Override model name. Defaults to DEFAULT_MODEL from .env.
    
    Returns:
        An instance of the appropriate LLMProvider subclass.
    """
    load_dotenv()

    provider = provider_name or os.getenv("DEFAULT_PROVIDER", "openai")
    model = model_name or os.getenv("DEFAULT_MODEL", "")

    provider = provider.strip().lower()

    if provider == "openai":
        from src.core.openai_provider import OpenAIProvider
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not set in .env")
        model = model or "gpt-4o"
        return OpenAIProvider(model_name=model, api_key=api_key)

    elif provider == "google" or provider == "gemini":
        from src.core.gemini_provider import GeminiProvider
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set in .env")
        model = model or "gemini-2.5-flash"
        return GeminiProvider(model_name=model, api_key=api_key)

    elif provider == "local":
        from src.core.local_provider import LocalProvider
        model_path = os.getenv("LOCAL_MODEL_PATH", "./models/Phi-3-mini-4k-instruct-q4.gguf")
        return LocalProvider(model_path=model_path)

    else:
        raise ValueError(
            f"Unknown provider: '{provider}'. "
            f"Supported providers: openai, google, local. "
            f"Set DEFAULT_PROVIDER in your .env file."
        )
