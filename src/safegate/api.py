"""Real FastAPI backend for SafeGate-AI 3D Studio single-step debugger.

Exposes:
- GET  /api/health       : Backend & live LLM status (Gemini / OpenAI-compatible / Mock)
- POST /api/trace        : Execute real SafeGate-AI pipeline and return full per-node TraceResponse
- GET  /api/audit-logs   : Read real persisted SQLite audit_logs records
- GET  /api/architecture : Read docs/architecture.json
- PUT  /api/architecture : Persist updated 3D architecture JSON back to docs/architecture.json
- GET  /                 : Serve docs/index.html directly (same-origin, zero CORS friction)
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from safegate.audit_logger import AuditLogger
from safegate.llm_client import create_llm_client_from_env
from safegate.rbac_retriever import RBACRetriever
from safegate.schemas import Department, SecurityLevel, TraceResponse, UserContext
from safegate.tracer import SafeGateTracer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DOCS_PATH = REPO_ROOT / "data" / "sample_docs.json"
DEFAULT_ARCH_PATH = REPO_ROOT / "docs" / "architecture.json"
DEFAULT_INDEX_PATH = REPO_ROOT / "docs" / "index.html"


class TraceRequest(BaseModel):
    query: str = Field(..., max_length=3000)
    user_id: str = "demo_user"
    username: str = "值班养护员"
    department: Department = Department.MAINTENANCE
    clearance_level: SecurityLevel = SecurityLevel.INTERNAL
    managed_sections: list[str] = Field(default_factory=list)
    top_k: int = Field(default=3, ge=1, le=10)


class _SimpleRateLimiter:
    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self._hits.setdefault(key, deque())
        while q and now - q[0] > self.window_seconds:
            q.popleft()
        if len(q) >= self.max_requests:
            return False
        q.append(now)
        return True


def create_app(
    docs_path: Path = DEFAULT_DOCS_PATH,
    arch_path: Path = DEFAULT_ARCH_PATH,
    db_path: str | Path = ":memory:",
    llm_client: Optional[Any] = None,
    demo_pin: Optional[str] = None,
    rate_limit_per_min: int = 30,
) -> FastAPI:
    app = FastAPI(title="SafeGate-AI Live 3D Debugger API", version="3.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    audit_logger = AuditLogger(db_path=db_path)
    retriever = RBACRetriever.from_json_file(docs_path, audit_logger=audit_logger)
    resolved_llm = llm_client if llm_client is not None else create_llm_client_from_env()
    tracer = SafeGateTracer(retriever=retriever, audit_logger=audit_logger, llm_client=resolved_llm)
    limiter = _SimpleRateLimiter(max_requests=rate_limit_per_min, window_seconds=60)
    configured_pin = demo_pin if demo_pin is not None else os.getenv("SAFEGATE_DEMO_PIN", "").strip()

    def _verify_pin(x_demo_pin: Optional[str]) -> None:
        if configured_pin and (x_demo_pin or "").strip() != configured_pin:
            raise HTTPException(status_code=401, detail="访问口令（X-Demo-Pin）无效或缺失。")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "3.0.0",
            "llm_backend": tracer.llm_backend_label,
            "is_live_llm": tracer.is_live_llm,
            "pin_required": bool(configured_pin),
            "corpus_size": len(retriever._documents),
        }

    @app.post("/api/trace", response_model=TraceResponse)
    def run_trace(
        payload: TraceRequest,
        request: Request,
        x_demo_pin: Optional[str] = Header(default=None),
    ) -> TraceResponse:
        _verify_pin(x_demo_pin)
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.allow(client_ip):
            raise HTTPException(status_code=429, detail="请求过于频繁，请 1 分钟后再试（防额度刷爆保护）。")

        user = UserContext(
            user_id=payload.user_id,
            username=payload.username,
            department=payload.department,
            clearance_level=payload.clearance_level,
            managed_sections=payload.managed_sections,
        )
        result = tracer.trace_query(query=payload.query, user=user, top_k=payload.top_k)
        audit_logger.save_trace(
            trace_id=result.trace_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            user_id=user.user_id,
            department=user.department.value,
            query=result.query,
            route_layer=result.route_layer.value,
            blocked_reason=result.blocked_reason,
            total_latency_ms=result.total_latency_ms,
            payload_dict=result.model_dump(mode="json"),
        )
        return result

    @app.get("/api/audit-logs")
    def get_audit_logs(limit: int = 20, x_demo_pin: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _verify_pin(x_demo_pin)
        safe_limit = max(1, min(limit, 100))
        return {"logs": audit_logger.get_recent_logs(limit=safe_limit)}

    @app.get("/api/traces")
    def list_traces(limit: int = 10, x_demo_pin: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _verify_pin(x_demo_pin)
        safe_limit = max(1, min(limit, 50))
        return {"traces": audit_logger.get_recent_traces(limit=safe_limit)}

    @app.get("/api/traces/{trace_id}")
    def get_trace_detail(trace_id: str, x_demo_pin: Optional[str] = Header(default=None)) -> dict[str, Any]:
        _verify_pin(x_demo_pin)
        detail = audit_logger.get_trace(trace_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Trace {trace_id} not found")
        return detail

    @app.get("/api/architecture")
    def get_architecture() -> dict[str, Any]:
        if not arch_path.exists():
            raise HTTPException(status_code=404, detail="architecture.json not found")
        return json.loads(arch_path.read_text(encoding="utf-8"))

    @app.put("/api/architecture")
    def save_architecture(
        body: dict[str, Any],
        x_demo_pin: Optional[str] = Header(default=None),
    ) -> dict[str, Any]:
        _verify_pin(x_demo_pin)
        if not isinstance(body.get("nodes"), list) or not isinstance(body.get("edges"), list):
            raise HTTPException(status_code=400, detail="JSON 必须包含 nodes 和 edges 数组")
        arch_path.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"saved": True, "node_count": len(body["nodes"]), "edge_count": len(body["edges"])}

    @app.get("/architecture.json")
    def serve_arch_json() -> FileResponse:
        return FileResponse(arch_path, media_type="application/json")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(DEFAULT_INDEX_PATH, media_type="text/html")

    return app


def _resolve_default_db_path() -> str:
    env_path = os.getenv("SAFEGATE_DB_PATH", "").strip()
    if env_path:
        if env_path != ":memory:":
            Path(env_path).parent.mkdir(parents=True, exist_ok=True)
        return env_path
    data_dir = REPO_ROOT / ".safegate_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    return str(data_dir / "audit.db")


app = create_app(db_path=_resolve_default_db_path())
