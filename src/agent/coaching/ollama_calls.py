"""Ollama calls shared by the coaching notes, the follow-up chat and the evaluation: one call at a time,
a retry after freeing GPU memory, and replies in a JSON format."""

import json
import re
from threading import Lock

from httpx import RequestError
from ollama import Client, ResponseError

from agent.knowledge.retrieval import release_knowledge_gpu


OLLAMA_CALL_LOCK = Lock()


def release_ollama_gpu(client: Client, model: str) -> bool:
    """Ask Ollama to unload the configured model if it is resident on the GPU."""
    if not OLLAMA_CALL_LOCK.acquire(blocking=False):
        return False
    try:
        resident = any(
            (entry.model or entry.name) in {model, f"{model}:latest"} and entry.size_vram
            for entry in client.ps().models
        )
        if resident:
            client.generate(model=model, keep_alive=0)
            return True
    except (ConnectionError, RequestError, ResponseError):
        # Keyword retrieval can still run if Ollama cannot free the model.
        pass
    finally:
        OLLAMA_CALL_LOCK.release()
    return False


def chat_with_gpu_retry(client: Client, **kwargs):
    """Retry an Ollama call once if unloading ColQwen can make room."""
    try:
        with OLLAMA_CALL_LOCK:
            return client.chat(**kwargs)
    except ResponseError as error:
        memory_error = re.search(
            r"out of memory|not enough (?:free )?(?:gpu memory|vram)|(?:failed|unable) to allocate .*buffer",
            str(error), re.I,
        )
        if not memory_error or not release_knowledge_gpu():
            raise
    with OLLAMA_CALL_LOCK:
        return client.chat(**kwargs)


def ask_json(client: Client, model: str, messages: list[dict], schema: dict, *, think: bool, options: dict) -> dict:
    """The model's reply in the given JSON format, or {} if it is not a JSON object."""
    response = chat_with_gpu_retry(client, model=model, messages=messages, format=schema, think=think, stream=False, options=options)
    if think and response.done_reason == "length":  # thinking hit the num_predict cap: answer without it
        response = chat_with_gpu_retry(client, model=model, messages=messages, format=schema, think=False, stream=False, options=options)
    try:
        reply = json.loads(response.message.content or "{}")
    except ValueError:
        return {}
    return reply if isinstance(reply, dict) else {}
