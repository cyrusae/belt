"""flex mode: sync requests with service_tier "flex" (cheaper, lower priority)."""

from __future__ import annotations

import openai

from harness.modes.sync import SyncMode


class FlexForbidden(Exception):
    """The workspace is not allowed to use the flex tier (HTTP 403)."""

    fatal_state = "aborted_flex_forbidden"


class FlexMode(SyncMode):
    name = "flex"

    def default_timeout(self, settings) -> float:
        return settings.flex_timeout_s

    async def call(self, ctx, req, row):
        try:
            result, attempts = await ctx.call_with_retries(req, {"service_tier": "flex"})
        except openai.PermissionDeniedError as exc:
            raise FlexForbidden(
                "HTTP 403: this OpenRouter workspace does not allow service_tier 'flex'. "
                "Ask an admin to enable it, or use mode='sync'."
            ) from exc
        except (openai.RateLimitError, openai.InternalServerError) as exc:
            # Flex capacity ran out even after retries. Never silently switch to full price.
            if not ctx.batch.flex_fallback:
                raise
            row["flex_fallback"] = True
            ctx.warn_once("flex_fallback", f"Flex capacity error ({exc}); fell back to default tier.")
            result, attempts = await ctx.call_with_retries(req)
            attempts += getattr(exc, "attempts", 0)
        if result["service_tier"] != "flex" and not row.get("flex_fallback"):
            ctx.warn_once(
                "flex_not_honored",
                f"Asked for flex but the response reported service_tier="
                f"{result['service_tier']!r}; the model may have no flex endpoints, so you "
                "are paying standard rates.",
            )
        return result, attempts
