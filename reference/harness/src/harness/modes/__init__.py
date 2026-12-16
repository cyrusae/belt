"""Execution modes. Each one turns a batch's requests into logged results.

A mode is a class with `run(ctx)`; pick one by name with `get_mode`.
"""

from __future__ import annotations


class Mode:
    name = ""

    def default_timeout(self, settings) -> float:
        return settings.timeout_s

    async def run(self, ctx) -> None:
        raise NotImplementedError


def get_mode(name: str, provider=None) -> Mode:
    if provider is not None and provider.api == "anthropic" and name == "batch":
        from harness.modes.anthropic_batch import AnthropicBatchMode

        return AnthropicBatchMode()
    from harness.modes.batch import BatchMode
    from harness.modes.flex import FlexMode
    from harness.modes.sync import SyncMode

    modes = {"sync": SyncMode, "flex": FlexMode, "batch": BatchMode}
    return modes[name]()
