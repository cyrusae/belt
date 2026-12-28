"""One module per API provider: how to build a request for it and how to read its answer.

Each module has the same surface: NAME, URL, KEY_ENV, MODES, NOT_NOW, NOT_SENDABLE, SEED,
and headers, check_setup, unsendable, build, read, input_tokens_at_most, worst_cost.
"""

from belt.providers import anthropic, openrouter, vllm

BY_NAME = {openrouter.NAME: openrouter, anthropic.NAME: anthropic,
           **{name: vllm for name in vllm.NAMES}}  # fmt: skip


def get(name: str | None):
    """The provider module for a setup's api_provider, or None if belt cannot send to it."""
    return BY_NAME.get(name or "")


def own_hardware(name: str | None) -> bool:
    """Is this route a server the researcher runs or rents, with no price per request?"""
    return bool(getattr(get(name), "OWN_HARDWARE", False))
