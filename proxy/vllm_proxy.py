#!/usr/bin/env python3
"""OpenAI-compatible router whose live backend list comes from Slurm.

The serving configuration is authoritative for model names and ports; Slurm is
 authoritative for whether an instance is running and on which node.
"""

import asyncio
import os
import shlex
import subprocess
import time
from typing import Any

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

ROOT = os.environ.get("VLLM_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
CONFIG = os.environ.get("VLLM_CONFIG", f"{ROOT}/models_to_serve.conf")
SLURM_USER = os.environ.get("VLLM_SLURM_USER", "lheltai")
SLURM_PARTITION = os.environ.get("VLLM_SLURM_PARTITION", "gpu_idle")
REFRESH_SECONDS = float(os.environ.get("VLLM_DISCOVERY_REFRESH", "5"))
TIMEOUT = httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=5.0)
HEALTH_TIMEOUT = httpx.Timeout(2.0)

app = FastAPI(title="Local vLLM Proxy")
_cache: tuple[float, list[dict[str, Any]]] = (0.0, [])
_cache_lock = asyncio.Lock()


def configured_instances() -> list[dict[str, Any]]:
    result = []
    try:
        with open(CONFIG) as stream:
            for line in stream:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    fields = shlex.split(line, comments=True)
                    if len(fields) < 8 or fields[0].startswith("#"):
                        continue
                    priority, served, model_dir, gpus, max_len, kv, parser, port = fields[:8]
                    result.append({
                        "instance": f"{priority}-{served}",
                        "model": served,
                        "port": int(port),
                        "priority": int(priority),
                        "gpus": int(gpus),
                    })
                except (ValueError, TypeError):
                    continue
    except OSError:
        return []
    return sorted(result, key=lambda x: (x["priority"], x["instance"]))


def running_jobs() -> dict[str, list[tuple[str, str]]]:
    """Return running vLLM jobs as instance -> [(node, job_id), ...]."""
    try:
        proc = subprocess.run(
            ["squeue", "-h", "-u", SLURM_USER, "-p", SLURM_PARTITION,
             "-o", "%j|%t|%N|%A"],
            check=True, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return {}

    jobs: dict[str, list[tuple[str, str]]] = {}
    for line in proc.stdout.splitlines():
        parts = line.split("|", 3)
        if len(parts) != 4:
            continue
        name, state, nodes, job_id = parts
        if state != "R" or not name.startswith("vllm-"):
            continue
        # This deployment requests one node per job. Expand compressed names
        # when possible; retaining the original is still useful as a fallback.
        try:
            expanded = subprocess.run(
                ["scontrol", "show", "hostnames", nodes],
                check=True, capture_output=True, text=True, timeout=3,
            ).stdout.split()
        except (OSError, subprocess.SubprocessError):
            expanded = [nodes]
        for node in expanded:
            jobs.setdefault(name[5:], []).append((node, job_id))
    return jobs


def discover_candidates() -> list[dict[str, Any]]:
    jobs = running_jobs()
    candidates = []
    for item in configured_instances():
        for node, job_id in jobs.get(item["instance"], []):
            base = f"http://{node}:{item['port']}"
            candidates.append({
                **item,
                "job_id": job_id,
                "node": node,
                "url": f"{base}/v1",
                "health": f"{base}/health",
                "models": f"{base}/v1/models",
            })
    return candidates


async def healthy(backend: dict[str, Any]) -> bool:
    try:
        async with httpx.AsyncClient(timeout=HEALTH_TIMEOUT) as client:
            health = await client.get(backend["health"])
            if health.status_code != 200:
                return False
            models = await client.get(backend["models"])
            if models.status_code != 200:
                return False
            data = models.json().get("data", [])
            return any(m.get("id") == backend["model"] for m in data)
    except Exception:
        return False


async def get_backends() -> list[dict[str, Any]]:
    global _cache
    now = time.monotonic()
    if now - _cache[0] < REFRESH_SECONDS:
        return _cache[1]
    async with _cache_lock:
        now = time.monotonic()
        if now - _cache[0] < REFRESH_SECONDS:
            return _cache[1]
        candidates = discover_candidates()
        results = await asyncio.gather(*(healthy(b) for b in candidates))
        _cache = (time.monotonic(), [b for b, ok in zip(candidates, results) if ok])
        return _cache[1]


async def find_backend(model: str) -> dict[str, Any]:
    all_candidates = [b for b in discover_candidates() if b["model"] == model]
    backends = [b for b in await get_backends() if b["model"] == model]
    if not all_candidates:
        raise HTTPException(404, f"No configured backend for model '{model}'")
    if not backends:
        raise HTTPException(503, f"Model '{model}' has no healthy backend")
    return backends[0]


@app.get("/health")
async def health():
    backends = await get_backends()
    return {"status": "ok", "healthy": [b["model"] for b in backends], "time": time.time()}


@app.get("/v1/models")
async def models():
    backends = await get_backends()
    seen = set()
    data = []
    for backend in backends:
        if backend["model"] in seen:
            continue
        seen.add(backend["model"])
        data.append({"id": backend["model"], "object": "model", "owned_by": "local-vllm"})
    return {"object": "list", "data": data}


async def proxy_openai_request(request: Request, endpoint: str):
    body = await request.json()
    model = body.get("model")
    if not model:
        raise HTTPException(400, "Missing 'model' field")

    backend = await find_backend(model)
    target_url = f"{backend['url'].rstrip('/')}/{endpoint}"
    headers = {
        "content-type": "application/json",
        "authorization": request.headers.get("authorization", "Bearer dummy"),
    }
    client = httpx.AsyncClient(timeout=TIMEOUT)
    if body.get("stream", False):
        async def stream_response():
            try:
                async with client.stream("POST", target_url, headers=headers, json=body) as response:
                    async for chunk in response.aiter_bytes():
                        yield chunk
            finally:
                await client.aclose()
        return StreamingResponse(stream_response(), media_type="text/event-stream")

    try:
        response = await client.post(target_url, headers=headers, json=body)
        return JSONResponse(status_code=response.status_code, content=response.json())
    finally:
        await client.aclose()


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    return await proxy_openai_request(request, "chat/completions")


@app.post("/v1/completions")
async def completions(request: Request):
    return await proxy_openai_request(request, "completions")


@app.post("/v1/responses")
async def responses(request: Request):
    return await proxy_openai_request(request, "responses")
