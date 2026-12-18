"""One serialization and target transform for training and per-NPU routing."""

import json
import math

import numpy as np

FEATURE_VERSION = "single_npu_prompt_edges_quantiles_v1"
TARGET_TRANSFORM = "log1p(e2e_seconds/0.1)"
DEFAULT_MAX_LENGTH = 512


def _nonnegative_number(value, name, integral=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not bool")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    if integral and number != int(number):
        raise ValueError(f"{name} must be integral")
    return int(number) if integral else number


def make_features(messages, state):
    """Use only request text and the candidate's request-time custom metrics.

    Missing metrics raise rather than becoming an apparently idle NPU. Extra
    state fields, including IDs, cache usage and generated lengths, are ignored.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty OpenAI message list")
    text_parts = []
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("each message must contain string content")
        text_parts.append(message["content"])
    text = " ".join(text_parts)
    if not text.strip():
        raise ValueError("request text is empty")
    if not isinstance(state, dict):
        raise ValueError("state must be the custom metrics JSON object")
    required = ("engine_running_requests", "engine_waiting_requests", "inflight_prompt_token_lengths")
    missing = [key for key in required if key not in state]
    if missing:
        raise ValueError(f"missing request-time state metrics: {', '.join(missing)}")
    running = _nonnegative_number(state[required[0]], required[0], integral=True)
    waiting = _nonnegative_number(state[required[1]], required[1], integral=True)
    lengths = state[required[2]]
    if not isinstance(lengths, list):
        raise ValueError("inflight_prompt_token_lengths must be a list")
    lengths = [_nonnegative_number(value, "inflight prompt tokens", integral=True) for value in lengths]
    quantiles = np.percentile(lengths, [99, 90, 75, 50, 25], method="linear") if lengths else [0] * 5
    parts = [f"running={running}", f"waiting={waiting}", f"inflight_count={len(lengths)}"]
    parts.extend(f"p{percentile}={value:.6g}" for percentile, value in zip([99, 90, 75, 50, 25], quantiles))
    parts.extend([
        f"request_chars={len(text)}",
        "first150=" + json.dumps(text[:150], ensure_ascii=False),
        "last150=" + json.dumps(text[-150:], ensure_ascii=False),
    ])
    return " | ".join(parts)


def encode_latency(e2e_s):
    return math.log1p(_nonnegative_number(e2e_s, "e2e_s") / 0.1)


def decode_latency(logit):
    value = float(logit)
    if not math.isfinite(value):
        raise ValueError("latency logit must be finite")
    try:
        return max(0.0, math.expm1(value) * 0.1)
    except OverflowError as exc:
        raise ValueError("latency logit overflow") from exc
