from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from cot_proxy.config import Settings, load_settings
from cot_proxy.runtime_store import (
    OpenCodeProfile,
    RuntimeStore,
    resolve_api_key_value,
    sync_opencode_provider,
)
from cot_proxy.shadow_cache import ShadowCoTCache, TraceRecorder
from cot_proxy.stream_anthropic import transform_anthropic_sse
from cot_proxy.stream_openai import transform_openai_sse
from cot_proxy.summarizer import (
    IncrementalSummarizer,
    SummarizerAuth,
    SummaryState,
    extract_user_intent,
)

logger = logging.getLogger("cot_proxy")

_HOP_BY_HOP_REQ = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "accept-encoding",
    "x-cot-proxy-mode",
}

_HOP_BY_HOP_RESP = {
    "content-length",
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
}

_PLACEHOLDER_KEYS = {"", "cot-proxy-local", "local", "dummy", "none"}


class ProfileUpsertRequest(BaseModel):
    name: str
    api_key: str = ""
    openai_base_url: str = "https://opencode.ai/inference/go/openai"
    anthropic_base_url: str = "https://opencode.ai/inference/go/anthropic"
    session_id: str = "ses_cot_proxy_local"
    activate: bool = False


class SyncOpenCodeRequest(BaseModel):
    models: list[str]


class TestSummarizerRequest(BaseModel):
    sample_cot: str = (
        "Let me first inspect auth_middleware.py to see how incoming JWT expiration timestamps are validated. "
        "Wait, actually the server compares milliseconds against seconds, causing valid tokens to fail!"
    )


def _extract_incoming_api_key(headers: Any) -> str | None:
    auth_hdr = headers.get("authorization", "").strip()
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    if headers.get("x-api-key"):
        return headers.get("x-api-key", "").strip()
    return None


def _extract_summarizer_auth(
    headers: Any,
    *,
    effective_api_key: str | None,
    default_session: str,
) -> SummarizerAuth:
    extra: dict[str, str] = {}
    session_hdr = headers.get("x-opencode-session") or default_session
    if session_hdr:
        extra["x-opencode-session"] = session_hdr
    return SummarizerAuth(api_key=effective_api_key, extra_headers=extra)


def _filter_request_headers(headers: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in _HOP_BY_HOP_REQ:
            continue
        out[k] = v
    out["accept-encoding"] = "identity"
    return out


def _filter_response_headers(headers: httpx.Headers, *, is_sse: bool) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in _HOP_BY_HOP_RESP:
            continue
        out[k] = v
    if is_sse:
        out["cache-control"] = "no-cache"
        out["x-accel-buffering"] = "no"
    return out


def create_app(
    settings: Settings | None = None,
    *,
    upstream_client: httpx.AsyncClient | None = None,
    summarizer_client: httpx.AsyncClient | None = None,
    state_path: Path | None = None,
    shadow_db_path: Path | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    store = RuntimeStore(cfg, state_path=state_path)
    shadow_cache = ShadowCoTCache(
        max_entries=cfg.shadow_cache_max_entries,
        db_path=shadow_db_path if shadow_db_path is not None else cfg.shadow_cache_db,
    )
    trace_recorder = TraceRecorder(log_dir=cfg.trace_log_dir, enabled=cfg.trace_enabled)

    owns_upstream = upstream_client is None
    up_client = upstream_client or httpx.AsyncClient(
        timeout=httpx.Timeout(cfg.upstream_timeout_sec, connect=15.0),
        follow_redirects=True,
    )
    summarizer = IncrementalSummarizer(cfg, client=summarizer_client)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        shadow_cache.close()
        await summarizer.aclose()
        if owns_upstream:
            await up_client.aclose()

    app = FastAPI(title="cot-summary-proxy", version="0.2.0", lifespan=lifespan)
    app.state.settings = cfg
    app.state.store = store
    app.state.shadow_cache = shadow_cache
    app.state.trace_recorder = trace_recorder
    app.state.summarizer = summarizer

    def _build_status_payload() -> dict[str, Any]:
        m = store.metrics
        recent = trace_recorder.recent(limit=20)
        latencies = [t["first_summary_latency_ms"] for t in recent if t.get("first_summary_latency_ms") is not None]
        raw_total = sum(t.get("raw_chars", 0) for t in recent)
        sum_total = sum(t.get("summary_chars", 0) for t in recent)
        compression = round(raw_total / sum_total, 2) if sum_total > 0 else None
        avg_latency = round(sum(latencies) / len(latencies), 1) if latencies else None
        prof = store.active_profile()
        resolved_key = resolve_api_key_value(prof.api_key)
        return {
            "status": "ok",
            "uptime_sec": round(time.time() - m.started_at, 1),
            "active_streams": m.active_streams,
            "total_requests": m.total_requests,
            "total_traces": len(recent),
            "shadow_cache_size": shadow_cache.size,
            "shadow_hits": shadow_cache.hits,
            "shadow_misses": shadow_cache.misses,
            "avg_compression_ratio": compression,
            "avg_first_summary_latency_ms": avg_latency,
            "last_model": m.last_model,
            "last_profile": m.last_profile,
            "last_request_at": m.last_request_at,
            "last_error": m.last_error,
            "key_ready": bool(resolved_key),
            "config": store.snapshot_config(),
        }

    @app.get("/_proxy/health")
    async def health() -> JSONResponse:
        prof = store.active_profile()
        return JSONResponse(
            {
                "status": "ok",
                "active_profile": store.active_profile_name,
                "summarizer_mode": cfg.summarizer_mode,
                "summarizer_base_url": cfg.summarizer_base_url,
                "summarizer_model": cfg.summarizer_model,
                "summary_style": cfg.summary_style,
                "thinking_model": store.thinking_model,
                "upstream_anthropic_url": prof.anthropic_base_url,
                "upstream_openai_url": prof.openai_base_url,
                "enable_shadow_replay": cfg.enable_shadow_replay,
                "shadow_cache_size": shadow_cache.size,
                "chunker": {
                    "min_chars": cfg.chunk_min_chars,
                    "soft_chars": cfg.chunk_soft_chars,
                    "hard_chars": cfg.chunk_hard_chars,
                    "idle_flush_sec": cfg.chunk_idle_flush_sec,
                    "final_flush_timeout_sec": cfg.final_flush_timeout_sec,
                },
            }
        )

    @app.get("/_proxy/status")
    async def status() -> JSONResponse:
        return JSONResponse(_build_status_payload())

    @app.get("/_proxy/config")
    async def get_config() -> JSONResponse:
        return JSONResponse(store.snapshot_config())

    @app.post("/_proxy/config")
    async def update_config(request: Request) -> JSONResponse:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Config body must be a JSON object")
        store.update_config(payload)
        return JSONResponse(store.snapshot_config())

    @app.post("/_proxy/profiles")
    async def upsert_profile(body: ProfileUpsertRequest) -> JSONResponse:
        name = body.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Profile name is required")
        prof = OpenCodeProfile(
            name=name,
            api_key=body.api_key.strip(),
            openai_base_url=body.openai_base_url.strip() or "https://opencode.ai/inference/go/openai",
            anthropic_base_url=body.anthropic_base_url.strip() or "https://opencode.ai/inference/go/anthropic",
            session_id=body.session_id.strip() or "ses_cot_proxy_local",
        )
        store.upsert_profile(prof, activate=body.activate)
        return JSONResponse(store.snapshot_config())

    @app.post("/_proxy/profiles/{name}/activate")
    async def activate_profile(name: str) -> JSONResponse:
        if not store.activate_profile(name):
            raise HTTPException(status_code=404, detail=f"Profile not found: {name}")
        return JSONResponse(store.snapshot_config())

    @app.delete("/_proxy/profiles/{name}")
    async def delete_profile(name: str) -> JSONResponse:
        if not store.delete_profile(name):
            raise HTTPException(status_code=400, detail="Cannot delete missing or last remaining profile")
        return JSONResponse(store.snapshot_config())

    @app.get("/_proxy/models")
    async def list_upstream_models() -> JSONResponse:
        prof = store.active_profile()
        tok = resolve_api_key_value(prof.api_key)
        if not tok:
            raise HTTPException(status_code=400, detail="Active profile has no resolved API key")
        url = prof.openai_base_url.rstrip("/") + "/v1/models"
        headers = {
            "Authorization": f"Bearer {tok}",
            "x-opencode-session": prof.session_id,
        }
        try:
            resp = await up_client.get(url, headers=headers, timeout=15.0)
            resp.raise_for_status()
            data = resp.json()
            models = [
                {"id": item.get("id", ""), "name": item.get("name") or item.get("id", "")}
                for item in (data.get("data") or [])
                if isinstance(item, dict) and item.get("id")
            ]
            return JSONResponse({"profile": prof.name, "models": models})
        except Exception as exc:
            store.metrics.last_error = f"models fetch failed: {exc}"
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/_proxy/test")
    async def test_summarizer(body: TestSummarizerRequest | None = None) -> JSONResponse:
        sample = (body.sample_cot if body else TestSummarizerRequest().sample_cot)
        prof = store.active_profile()
        tok = resolve_api_key_value(prof.api_key)
        auth = SummarizerAuth(
            api_key=tok,
            extra_headers={"x-opencode-session": prof.session_id} if prof.session_id else {},
        )
        state = SummaryState(user_intent="Debug JWT auth validation")
        t0 = time.monotonic()
        pieces: list[str] = []
        async for piece in summarizer.summarize_stream_live(sample, state, allow_skip=False, auth=auth):
            pieces.append(piece)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        out_text = "".join(pieces).strip()
        return JSONResponse(
            {
                "ok": bool(out_text),
                "output": out_text,
                "latency_ms": latency_ms,
                "profile": prof.name,
                "summarizer_model": cfg.summarizer_model,
                "summary_style": cfg.summary_style,
            }
        )

    @app.post("/_proxy/sync-opencode")
    async def sync_opencode(body: SyncOpenCodeRequest) -> JSONResponse:
        try:
            res = sync_opencode_provider(
                models=body.models,
                proxy_host=cfg.proxy_host,
                proxy_port=cfg.proxy_port,
            )
            return JSONResponse({"ok": True, **res})
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/_proxy/traces")
    async def get_traces(limit: int = 20) -> JSONResponse:
        return JSONResponse({"traces": trace_recorder.recent(limit=max(1, min(limit, 50)))})

    async def _proxy_request(
        request: Request,
        *,
        protocol: Literal["anthropic", "openai"],
        subpath: str,
    ) -> Response:
        prof = store.active_profile()
        base = prof.anthropic_base_url if protocol == "anthropic" else prof.openai_base_url
        target_url = base.rstrip("/") + "/" + subpath.lstrip("/")
        if request.url.query:
            target_url += "?" + request.url.query

        req_mode = request.headers.get("x-cot-proxy-mode", "").strip().lower()
        effective_passthrough = req_mode == "passthrough" or cfg.summarizer_mode == "passthrough"

        incoming_key = _extract_incoming_api_key(request.headers)
        effective_api_key = incoming_key
        injected_fallback = False
        if not incoming_key or incoming_key.lower() in _PLACEHOLDER_KEYS:
            fallback = resolve_api_key_value(prof.api_key)
            if fallback:
                effective_api_key = fallback
                injected_fallback = True

        summarizer_auth = _extract_summarizer_auth(
            request.headers,
            effective_api_key=effective_api_key,
            default_session=prof.session_id,
        )

        fwd_headers = _filter_request_headers(request.headers)
        if injected_fallback and effective_api_key:
            for k in list(fwd_headers.keys()):
                if k.lower() in ("authorization", "x-api-key"):
                    fwd_headers.pop(k, None)
            fwd_headers["authorization"] = f"Bearer {effective_api_key}"
        if not any(k.lower() == "x-opencode-session" for k in fwd_headers) and prof.session_id:
            fwd_headers["x-opencode-session"] = prof.session_id

        raw_body = await request.body()

        is_target_stream_endpoint = (
            (protocol == "anthropic" and subpath.rstrip("/").endswith("messages"))
            or (protocol == "openai" and subpath.rstrip("/").endswith("chat/completions"))
        )

        user_intent = ""
        model_name = "unknown"
        wants_stream = False

        if raw_body and request.method.upper() == "POST":
            try:
                parsed = json.loads(raw_body)
                if isinstance(parsed, dict):
                    modified = False
                    if store.thinking_model_override and store.thinking_model.strip() and is_target_stream_endpoint:
                        parsed["model"] = store.thinking_model.strip()
                        modified = True
                    effort_ov = (store.reasoning_effort_override or "auto").strip().lower()
                    if effort_ov != "auto" and is_target_stream_endpoint:
                        if protocol == "openai":
                            parsed["reasoning_effort"] = "none" if effort_ov == "off" else effort_ov
                            modified = True
                        elif protocol == "anthropic" and effort_ov == "off":
                            parsed.pop("thinking", None)
                            modified = True

                    user_intent = extract_user_intent(parsed)
                    model_name = str(parsed.get("model") or "unknown")
                    wants_stream = bool(parsed.get("stream"))
                    if cfg.enable_shadow_replay and is_target_stream_endpoint:
                        restored = (
                            shadow_cache.restore_anthropic_messages(parsed)
                            if protocol == "anthropic"
                            else shadow_cache.restore_openai_messages(parsed)
                        )
                        if restored > 0:
                            logger.info("Shadow-replayed %d %s reasoning block(s)", restored, protocol)
                            modified = True
                    if modified:
                        raw_body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
            except json.JSONDecodeError:
                pass

        store.metrics.total_requests += 1
        store.metrics.last_request_at = time.time()
        store.metrics.last_profile = prof.name
        if model_name != "unknown":
            store.metrics.last_model = model_name

        try:
            upstream_req = up_client.build_request(
                method=request.method,
                url=target_url,
                headers=fwd_headers,
                content=raw_body if raw_body else None,
            )
            upstream_resp = await up_client.send(upstream_req, stream=True)
        except Exception as exc:
            store.metrics.last_error = f"upstream error: {exc}"
            raise

        if upstream_resp.status_code >= 400:
            body_bytes = await upstream_resp.aread()
            await upstream_resp.aclose()
            store.metrics.last_error = f"HTTP {upstream_resp.status_code}: {body_bytes[:180].decode('utf-8', errors='replace')}"
            return Response(
                content=body_bytes,
                status_code=upstream_resp.status_code,
                headers=_filter_response_headers(upstream_resp.headers, is_sse=False),
                media_type=upstream_resp.headers.get("content-type") or None,
            )

        content_type = upstream_resp.headers.get("content-type", "")
        is_sse = "text/event-stream" in content_type.lower()

        if not is_sse or not wants_stream or not is_target_stream_endpoint:
            body_bytes = await upstream_resp.aread()
            await upstream_resp.aclose()
            return Response(
                content=body_bytes,
                status_code=upstream_resp.status_code,
                headers=_filter_response_headers(upstream_resp.headers, is_sse=False),
                media_type=content_type or None,
            )

        resp_headers = _filter_response_headers(upstream_resp.headers, is_sse=True)

        if effective_passthrough:

            async def _passthrough_gen():
                store.metrics.active_streams += 1
                try:
                    async for chunk in upstream_resp.aiter_bytes():
                        yield chunk
                finally:
                    store.metrics.active_streams = max(0, store.metrics.active_streams - 1)
                    await upstream_resp.aclose()

            return StreamingResponse(
                _passthrough_gen(),
                status_code=upstream_resp.status_code,
                headers=resp_headers,
                media_type="text/event-stream",
            )

        async def _transformed_gen():
            store.metrics.active_streams += 1
            store.metrics.total_summarized_requests += 1
            try:
                if protocol == "anthropic":
                    async for chunk in transform_anthropic_sse(
                        upstream_response=upstream_resp,
                        settings=cfg,
                        summarizer=summarizer,
                        shadow_cache=shadow_cache,
                        trace_recorder=trace_recorder,
                        user_intent=user_intent,
                        model_name=model_name,
                        summarizer_auth=summarizer_auth,
                    ):
                        yield chunk
                else:
                    async for chunk in transform_openai_sse(
                        upstream_response=upstream_resp,
                        settings=cfg,
                        summarizer=summarizer,
                        shadow_cache=shadow_cache,
                        trace_recorder=trace_recorder,
                        user_intent=user_intent,
                        model_name=model_name,
                        summarizer_auth=summarizer_auth,
                    ):
                        yield chunk
            finally:
                store.metrics.active_streams = max(0, store.metrics.active_streams - 1)
                await upstream_resp.aclose()

        return StreamingResponse(
            _transformed_gen(),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
            media_type="text/event-stream",
        )

    @app.api_route(
        "/anthropic/{subpath:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    async def proxy_anthropic_prefixed(request: Request, subpath: str) -> Response:
        return await _proxy_request(request, protocol="anthropic", subpath=subpath)

    @app.api_route(
        "/openai/{subpath:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    async def proxy_openai_prefixed(request: Request, subpath: str) -> Response:
        return await _proxy_request(request, protocol="openai", subpath=subpath)

    @app.api_route("/v1/messages", methods=["POST", "OPTIONS"])
    async def proxy_anthropic_root_messages(request: Request) -> Response:
        return await _proxy_request(request, protocol="anthropic", subpath="v1/messages")

    @app.api_route("/v1/messages/{rest:path}", methods=["GET", "POST", "OPTIONS"])
    async def proxy_anthropic_root_messages_rest(request: Request, rest: str) -> Response:
        return await _proxy_request(request, protocol="anthropic", subpath=f"v1/messages/{rest}")

    @app.api_route("/v1/chat/completions", methods=["POST", "OPTIONS"])
    async def proxy_openai_root_chat(request: Request) -> Response:
        return await _proxy_request(request, protocol="openai", subpath="v1/chat/completions")

    @app.api_route("/v1/models", methods=["GET"])
    async def proxy_openai_root_models(request: Request) -> Response:
        return await _proxy_request(request, protocol="openai", subpath="v1/models")

    return app


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_settings()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.proxy_host, port=cfg.proxy_port, log_level="info")


if __name__ == "__main__":
    main()
