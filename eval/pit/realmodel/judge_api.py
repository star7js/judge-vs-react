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

Two more routes use the OpenAI SDK's Chat Completions call against another
server (the request both of them document):
  gemini-*     Google's OpenAI-compatible endpoint, key in GEMINI_API_KEY
  ollama/NAME  a model served by Ollama on this machine (NAME as `ollama
               list` shows it, e.g. ollama/qwen3-vl:8b); no key. OLLAMA_HOST
               overrides http://localhost:11434.
For these, effort "default" sends no reasoning setting at all, which is what
a model without a thinking mode needs.
"""
import os

# A vision call takes 2-30 s; this bounds a hung connection. A call that runs
# past it is retried by the caller and shows up as a >60 s latency, which is
# how the analysis tells backoff from deliberation, so keep it the same for
# every vendor unless a model's honest answers take longer.
TIMEOUT_S = float(os.environ.get("KEEN_API_TIMEOUT", "60"))

_OPENAI_PREFIXES = ("gpt-", "chat", "o1", "o3", "o4")
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_KEY_ENV = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY", "ollama": ""}


def provider_of(model: str) -> str:
    """'openai', 'gemini', 'ollama' or 'anthropic', from the model id."""
    if model.startswith(_OPENAI_PREFIXES):
        return "openai"
    if model.startswith("gemini-"):
        return "gemini"
    if model.startswith("ollama/"):
        return "ollama"
    return "anthropic"


def key_env(model: str) -> str:
    """Name of the environment variable holding this model's API key; "" for
    a local model, which needs none."""
    return _KEY_ENV[provider_of(model)]


def ollama_base_url() -> str:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    return host + "/v1/"


# The two Claude judges with committed sweeps keep the one-word tags their
# files were committed under. Every other id is used whole, so a later Sonnet
# cannot overwrite sonnet_boundary_sweep.jsonl.
_HISTORICAL_TAGS = {"claude-sonnet-4-6": "sonnet", "claude-haiku-4-5": "haiku"}


def model_tag(model: str) -> str:
    """Short tag for output file names: claude-sonnet-4-6 -> sonnet,
    claude-haiku-4-5-20251001 -> haiku (the committed names); any other id
    without its vendor prefix (claude-sonnet-5-5 -> sonnet-5-5, gpt-6.2-sol
    stays whole)."""
    for prefix, tag in _HISTORICAL_TAGS.items():
        if model == prefix or model.startswith(prefix + "-2"):
            return tag
    tag = model[len("claude-"):] if model.startswith("claude-") else model
    return tag.replace("/", "_").replace(":", "_")   # ollama/qwen3-vl:8b -> ollama_qwen3-vl_8b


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
    p = provider_of(model)
    if p == "openai":
        import openai
        return openai.OpenAI(timeout=TIMEOUT_S, max_retries=0)
    if p == "gemini":
        import openai
        return openai.OpenAI(api_key=os.environ.get("GEMINI_API_KEY"), base_url=GEMINI_BASE_URL,
                             timeout=TIMEOUT_S, max_retries=0)
    if p == "ollama":
        import openai
        return openai.OpenAI(api_key="ollama", base_url=ollama_base_url(),   # key required, ignored
                             timeout=TIMEOUT_S, max_retries=0)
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


def chat_request(model: str, effort: str, png_b64: str, prompt: str) -> dict:
    """The Chat Completions request for the gemini-* and ollama/* routes:
    image first, then the prompt. Effort "default" leaves the reasoning
    setting out."""
    req = {
        "model": model[len("ollama/"):] if model.startswith("ollama/") else model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }],
    }
    if effort and effort != "default":
        req["reasoning_effort"] = effort
    return req


def anthropic_request(model: str, effort: str, png_b64: str, prompt: str,
                      thinking_display: str | None = None) -> dict:
    """`thinking_display` ("summarized" or "omitted") sets whether the response
    carries the thinking text. Left None, the model's default applies:
    summarized through the 4.6 models, omitted after. It changes what is
    returned, not what is billed."""
    kw = thinking_kwargs(model, effort)
    if thinking_display:
        kw["thinking"] = {**kw["thinking"], "display": thinking_display}
    return {
        "model": model,
        **kw,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    }


def _field(obj, name):
    """obj.name or obj[name], whichever the SDK object supports; else None."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def ask_detailed(client, model: str, effort: str, png_b64: str, prompt: str,
                 thinking_display: str | None = None) -> dict:
    """One call, no retries. Returns {"text", "usage": {"input_tokens",
    "output_tokens"}, "thinking_tokens", "thinking", "stop"}.

    `thinking_tokens` is how many of the output tokens were reasoning, as the
    vendor reports it (Anthropic: usage.output_tokens_details.thinking_tokens;
    OpenAI: usage.output_tokens_details.reasoning_tokens), or None where the
    response does not say. `thinking` is the thinking text the response
    carried, "" if none. `stop` is the stop reason / status, which is how a
    truncated answer is told from a real one. On the Chat Completions routes
    the token counts are the server's prompt/completion counts; whether
    completion tokens include reasoning there is the server's choice, so
    compare those judges on `thinking_tokens` and seconds, not on totals."""
    p = provider_of(model)
    if p in ("gemini", "ollama"):
        r = client.chat.completions.create(**chat_request(model, effort, png_b64, prompt))
        choice = r.choices[0]
        msg = _field(choice, "message")
        u = _field(r, "usage")
        return {"text": _field(msg, "content") or "",
                "usage": {"input_tokens": _field(u, "prompt_tokens") or 0,
                          "output_tokens": _field(u, "completion_tokens") or 0},
                "thinking_tokens": _field(_field(u, "completion_tokens_details"), "reasoning_tokens"),
                "thinking": _field(msg, "reasoning") or _field(msg, "reasoning_content") or "",
                "stop": _field(choice, "finish_reason")}
    if p == "openai":
        r = client.responses.create(**openai_request(model, effort, png_b64, prompt))
        text = r.output_text or ""
        thinking, stop, tokens_key = "", _field(r, "status"), "reasoning_tokens"
    else:
        r = client.messages.create(**anthropic_request(model, effort, png_b64, prompt, thinking_display))
        text = "".join(b.text for b in r.content if b.type == "text")
        thinking = "\n".join(t for b in r.content if b.type == "thinking"
                             for t in [_field(b, "thinking")] if t)
        stop, tokens_key = _field(r, "stop_reason"), "thinking_tokens"
    u = _field(r, "usage")
    usage = {"input_tokens": _field(u, "input_tokens") or 0,
             "output_tokens": _field(u, "output_tokens") or 0}
    return {"text": text, "usage": usage,
            "thinking_tokens": _field(_field(u, "output_tokens_details"), tokens_key),
            "thinking": thinking, "stop": stop}


def ask(client, model: str, effort: str, png_b64: str, prompt: str) -> tuple[str, dict]:
    """One call, no retries. Returns (answer text, {"input_tokens",
    "output_tokens"}). Raises whatever the SDK raises."""
    d = ask_detailed(client, model, effort, png_b64, prompt)
    return d["text"], d["usage"]
