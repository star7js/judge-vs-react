"""One image + one prompt -> one text answer, from either vendor.

The judges in this directory were all Claude models. This module lets the
same judge code (sweep_agent.py, the batteries) ask an OpenAI model instead,
picked by model id, with nothing else changed: same prompt, same PNG, same
commit rule, same retry and latency accounting.

    client = make_client(model)                 # key from the environment
    text, usage = ask(client, model, effort, png_b64, prompt)

Anthropic models use ANTHROPIC_API_KEY and the Messages API with the thinking
configuration sweep_agent has always used. OpenAI models (ids starting
"gpt-", "o1/o3/o4", "chat") use OPENAI_API_KEY and the Responses API with
`reasoning={"effort": effort}`; which effort values a model accepts is
model-dependent, and an unsupported one is an API error on the first call.
"""
import os

# A vision call takes 2-30 s; this bounds a hung connection. A call that runs
# past it is retried by the caller and shows up as a >60 s latency, which is
# how the analysis tells backoff from deliberation, so keep it the same for
# every vendor unless a model's honest answers take longer.
TIMEOUT_S = float(os.environ.get("KEEN_API_TIMEOUT", "60"))

_OPENAI_PREFIXES = ("gpt-", "chat", "o1", "o3", "o4")


def provider_of(model: str) -> str:
    """'openai' or 'anthropic', from the model id."""
    return "openai" if model.startswith(_OPENAI_PREFIXES) else "anthropic"


def key_env(model: str) -> str:
    """Name of the environment variable holding this model's API key."""
    return "OPENAI_API_KEY" if provider_of(model) == "openai" else "ANTHROPIC_API_KEY"


def model_tag(model: str) -> str:
    """Short tag for output file names. Claude ids keep their historical
    one-word tag (claude-sonnet-4-6 -> sonnet); other vendors' ids are used
    whole (gpt-6.2-sol), since their second field is a version, not a name."""
    return model.split("-")[1] if provider_of(model) == "anthropic" else model


def thinking_kwargs(model: str, effort: str = "high") -> dict:
    """Anthropic per-model thinking configuration. Haiku 4.5 predates adaptive
    thinking and takes a token budget (effort does not apply); the 4.6+ models
    take adaptive thinking at `effort` (the S5 judge uses high)."""
    if model.startswith("claude-haiku-4-5"):
        return {"thinking": {"type": "enabled", "budget_tokens": 2048}, "max_tokens": 4096}
    return {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}, "max_tokens": 1500}


def make_client(model: str):
    """An SDK client for the model's vendor, with SDK retries off so every
    retry is the caller's and gets counted."""
    if provider_of(model) == "openai":
        import openai
        return openai.OpenAI(timeout=TIMEOUT_S, max_retries=0)
    import anthropic
    return anthropic.Anthropic(timeout=TIMEOUT_S, max_retries=0)


def openai_request(model: str, effort: str, png_b64: str, prompt: str) -> dict:
    """The Responses API request for one judged frame: image first, then the
    prompt, as in the Anthropic request."""
    return {
        "model": model,
        "reasoning": {"effort": effort},
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": f"data:image/png;base64,{png_b64}"},
                {"type": "input_text", "text": prompt},
            ],
        }],
    }


def anthropic_request(model: str, effort: str, png_b64: str, prompt: str) -> dict:
    return {
        "model": model,
        **thinking_kwargs(model, effort),
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    }


def ask(client, model: str, effort: str, png_b64: str, prompt: str) -> tuple[str, dict]:
    """One call, no retries. Returns (answer text, {"input_tokens",
    "output_tokens"}). Raises whatever the SDK raises."""
    if provider_of(model) == "openai":
        r = client.responses.create(**openai_request(model, effort, png_b64, prompt))
        text = r.output_text or ""
    else:
        r = client.messages.create(**anthropic_request(model, effort, png_b64, prompt))
        text = "".join(b.text for b in r.content if b.type == "text")
    u = getattr(r, "usage", None)
    usage = {"input_tokens": getattr(u, "input_tokens", 0) or 0,
             "output_tokens": getattr(u, "output_tokens", 0) or 0}
    return text, usage
