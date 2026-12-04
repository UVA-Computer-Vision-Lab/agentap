"""Model calls for the Direct protocol. Each call takes the two images and the prompt and returns
{"text", "usage", "raw"}.

`chat_completions` speaks the OpenAI Chat Completions API, which OpenAI, vLLM, SGLang and most hosted providers
serve. `responses` speaks the OpenAI Responses API. A model config (configs/models/*.yaml) names one of them.
"""
import base64
import json
import mimetypes
import os
from pathlib import Path

import requests


def _key(config):
    name = config.get("api_key_env")
    if not name:
        return None
    if not os.environ.get(name):
        raise ValueError(f"set {name} in the environment")
    return os.environ[name]


def _data_url(path):
    mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def messages(images, prompt, detail="high"):
    """IMAGE 1: <image> IMAGE 2: <image>, then the prompt, as one user message: the paper's layout."""
    content = []
    for index, image in enumerate(images, 1):
        content += [{"type": "text", "text": f"IMAGE {index}:"},
                    {"type": "image_url", "image_url": {"url": _data_url(image), "detail": detail}}]
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def _usage(usage, prompt_key, output_key, details_key):
    if not usage:
        return None
    return {"input_tokens": usage.get(prompt_key, 0), "output_tokens": usage.get(output_key, 0),
            "reasoning_tokens": (usage.get(details_key) or {}).get("reasoning_tokens", 0)}


def chat_completions(images, prompt, config):
    params = dict(config.get("params") or {})
    if {"model", "messages", "stream"} & set(params):
        raise ValueError("params cannot set model, messages or stream")
    body = {**params, "model": config["model"], "messages": messages(images, prompt, config.get("detail", "high"))}
    key = _key(config)
    response = requests.post(config["base_url"].rstrip("/") + "/chat/completions", json=body,
                             headers={"Authorization": f"Bearer {key}"} if key else {},
                             timeout=config.get("timeout", 3600))
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
    raw = response.json()
    content = ((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content)
    return {"text": content, "raw": raw,
            "usage": _usage(raw.get("usage"), "prompt_tokens", "completion_tokens", "completion_tokens_details")}


def responses(images, prompt, config):
    params = dict(config.get("params") or {})
    if {"model", "input", "stream"} & set(params):
        raise ValueError("params cannot set model, input or stream")
    parts = []
    for part in messages(images, prompt, config.get("detail", "high"))[0]["content"]:
        if part["type"] == "image_url":
            parts.append({"type": "input_image", "image_url": part["image_url"]["url"], "detail": part["image_url"]["detail"]})
        else:
            parts.append({"type": "input_text", "text": part["text"]})
    body = {**params, "model": config["model"], "input": [{"role": "user", "content": parts}]}
    response = requests.post(config["base_url"].rstrip("/") + "/responses", data=json.dumps(body),
                             headers={"Authorization": f"Bearer {_key(config)}", "Content-Type": "application/json"},
                             timeout=config.get("timeout", 3600))
    if response.status_code >= 400:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:500]}")
    raw = response.json()
    if raw.get("status") == "failed":
        raise RuntimeError(f"response failed: {raw.get('error')}")
    text = "".join(c.get("text") or "" for item in raw.get("output") or [] if item.get("type") == "message"
                   for c in item.get("content") or [] if c.get("type") == "output_text")
    return {"text": text, "raw": raw,
            "usage": _usage(raw.get("usage"), "input_tokens", "output_tokens", "output_tokens_details")}


CALLS = {"chat_completions": chat_completions, "responses": responses}
