"""HardBench's opt-in direct Chat Completions profile. Never persist authentication."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import hashlib
import os
from urllib.parse import urlsplit

from app.services.judge_provenance import object_sha256


MODEL = "gpt-6.1-terra"
HARNESS = f"deepseek-api+{MODEL}@xhigh"
KIMI_MODEL = "k3.1-pro-highspeed"
KIMI_HARNESS = f"deepseek-api+{KIMI_MODEL}@xhigh"
KIMI_BASE = "https://api.kimi.com/coding/v1"
KIMI_PLATFORM_MODEL = "kimi-k3.1-pro-highspeed"
KIMI_PLATFORM_HARNESS = f"deepseek-api+{KIMI_PLATFORM_MODEL}@max"
KIMI_PLATFORM_BASES = ("https://api.moonshot.ai/v1", "https://api.moonshot.cn/v1")
HARNESSES = {HARNESS: MODEL, KIMI_HARNESS: KIMI_MODEL, KIMI_PLATFORM_HARNESS: KIMI_PLATFORM_MODEL}
TRANSPORT = "openai-chat-direct"
_EXPECTED = ContextVar("expected_direct_judge_sha256", default=None)


def select(*harnesses):
    direct = set(harnesses) & HARNESSES.keys()
    if len(direct) > 1:
        raise ValueError("Cannot mix direct judge profiles in one run")
    return next(iter(direct), None)


def output_token_field(model):
    return "max_tokens" if model in (KIMI_MODEL, KIMI_PLATFORM_MODEL) else "max_completion_tokens"


def request_parameters(budget, model=MODEL):
    platform = model == KIMI_PLATFORM_MODEL
    return {"reasoning_effort": "max" if platform else "xhigh", output_token_field(model): budget,
            "response_format": {"type": "json_object"}, "stream": platform or model == KIMI_MODEL,
            **({"stream_options": {"include_usage": True}} if platform else {})}


@dataclass(frozen=True)
class DirectJudge:
    url: str
    budget: int
    model: str = MODEL

    @property
    def identity(self):
        return {"model": self.model, "api_protocol": "openai", "transport": TRANSPORT,
                "endpoint_sha256": hashlib.sha256(self.url.encode()).hexdigest(),
                "request_parameters": request_parameters(self.budget, self.model)}

    @classmethod
    def configured(cls, harness=HARNESS):
        if harness not in HARNESSES:
            raise ValueError("Unknown direct judge profile")
        model = HARNESSES[harness]
        key = os.environ.get("JUDGE_API_KEY", "")
        if not key or not all(32 < ord(c) < 127 for c in key):
            raise ValueError("Direct judge requires a valid JUDGE_API_KEY")
        if model == KIMI_PLATFORM_MODEL and key.startswith("sk-kimi-"):
            raise ValueError("Kimi Platform judge requires an Open Platform key, not a Coding Plan key")
        if os.environ.get("JUDGE_API_PROTOCOL", "openai") != "openai":
            raise ValueError("Direct judge requires JUDGE_API_PROTOCOL=openai")
        effort = request_parameters(1, model)["reasoning_effort"]
        if (os.environ.get("JUDGE_REASONING_EFFORT", effort) != effort
                or os.environ.get("JUDGE_DISABLE_THINKING") == "1"):
            raise ValueError(f"Direct judge requires {effort} reasoning")
        if (os.environ.get("JUDGE_USE_CURL") == "1" or os.environ.get("JUDGE_TRANSPORT")
                or os.environ.get("ARENA_JUDGE_TRANSPORT") or os.environ.get("JUDGE_TEMPERATURE")):
            raise ValueError("Direct judge does not accept transport or temperature overrides")
        base = os.environ.get("JUDGE_BASE_URL", "").rstrip("/")
        if model == KIMI_MODEL:
            base = base or KIMI_BASE
            if base not in (KIMI_BASE, KIMI_BASE + "/chat/completions"):
                raise ValueError("Kimi judge requires the official Coding endpoint")
        elif model == KIMI_PLATFORM_MODEL:
            base = base or KIMI_PLATFORM_BASES[0]
            if base.removesuffix("/chat/completions") not in KIMI_PLATFORM_BASES:
                raise ValueError("Kimi Platform judge requires an official Open Platform endpoint")
        try:
            parts = urlsplit(base)
            port = parts.port
        except ValueError:
            raise ValueError("Invalid direct judge HTTPS endpoint") from None
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or parts.password is not None or port == 0 or "?" in base or "#" in base
                or any(ord(c) <= 32 for c in base)):
            raise ValueError("Direct judge requires an HTTPS JUDGE_BASE_URL without URL credentials/query/fragment")
        try:
            budget = int(os.environ.get("JUDGE_MAX_OUTPUT_TOKENS", "32768"))
        except ValueError:
            raise ValueError("JUDGE_MAX_OUTPUT_TOKENS must be a positive integer") from None
        if budget <= 0:
            raise ValueError("JUDGE_MAX_OUTPUT_TOKENS must be a positive integer")
        config = cls(base if base.endswith("/chat/completions") else base + "/chat/completions", budget, model)
        if _EXPECTED.get() is not None and object_sha256(config.identity) != _EXPECTED.get():
            raise ValueError("Direct judge API settings differ from the frozen run")
        return config


@contextmanager
def pin_direct_judge(fingerprint, harness=HARNESS):
    """Context propagates into child coroutines and the existing API worker thread."""
    token = _EXPECTED.set(fingerprint)
    try:
        if fingerprint is not None:
            DirectJudge.configured(harness)
        yield
    finally:
        _EXPECTED.reset(token)
