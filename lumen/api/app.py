"""HTTP API：提交作业 / 查状态 / 下载产物。

启动：`python -m lumen serve`
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from ..engine.registry import load_workflow
from .store import JobStore
from .worker import JobRequest, Worker

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class JobBody(BaseModel):
    workflow: str = Field(..., description="工作流 id，如 portrait-retouch")
    image: str = Field(..., description="服务器本地图片路径")
    mask: str | None = Field(default=None, description="遮罩图路径（inpaint 必填）")
    params: dict = Field(default_factory=dict, description="参数覆盖，如 {denoise: 0.4}")
    seed: int = 12345


def create_app(
    *,
    workflow_dir: Path,
    out_dir: Path,
    db_path: Path,
    comfy_url: str = "http://127.0.0.1:8188",
    timeout_s: float = 1800,
    concurrency: int = 1,
) -> FastAPI:
    workflow_dir, out_dir, db_path = Path(workflow_dir), Path(out_dir), Path(db_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = JobStore(db_path)
    worker = Worker(workflow_dir=workflow_dir, out_dir=out_dir, store=store,
                    comfy_url=comfy_url, timeout_s=timeout_s, concurrency=concurrency)

    app = FastAPI(title="lumen", version="0.2.0", description="AI 图像处理工作流引擎")
    app.state.worker = worker
    app.state.store = store

    @app.on_event("startup")
    def _startup() -> None:  # pragma: no cover
        worker.start()

    @app.on_event("shutdown")
    def _shutdown() -> None:  # pragma: no cover
        worker.stop()

    # ---------- 页面 ----------

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        page = WEB_DIR / "index.html"
        if page.exists():
            return page.read_text(encoding="utf-8")
        return "<h1>lumen</h1><p>API 已启动，试试 <code>/api/workflows</code></p>"

    # ---------- 元信息 ----------

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "pending": worker.pending(), "counts": store.counts()}

    @app.get("/api/workflows")
    def workflows() -> dict:
        items = []
        for path in sorted(workflow_dir.glob("*.yaml")):
            wf = load_workflow(path)
            items.append({
                "id": wf.id,
                "version": wf.version,
                "display": wf.display,
                "description": wf.description,
                "estimate": wf.estimate,
                "requires": wf.requires,
                "params": {
                    name: {
                        "type": spec.type, "default": spec.default,
                        "min": spec.min, "max": spec.max,
                        "values": spec.values, "hint": spec.hint,
                    }
                    for name, spec in wf.params.items()
                },
            })
        return {"workflows": items}

    # ---------- 上传 ----------

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)) -> dict:
        """上传一张照片，返回服务器上的相对路径（直接填进作业的 image 字段）。"""
        import time as _time

        ext = Path(file.filename or "").suffix.lower()
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            raise HTTPException(400, f"只支持 png/jpg/jpeg/webp/bmp，收到 {ext or '无扩展名'}")

        upload_dir = Path("out/_in/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe = Path(file.filename).name.replace(" ", "_")
        name = f"{_time.strftime('%Y%m%d-%H%M%S')}_{safe}"
        dest = upload_dir / name
        dest.write_bytes(await file.read())

        if dest.stat().st_size == 0:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, "文件是空的")

        return {
            "path": str(dest).replace("\\", "\\"),
            "name": name,
            "size": dest.stat().st_size,
        }

    @app.get("/files/{name}")
    def uploaded_file(name: str) -> FileResponse:
        """查看已上传的图片（前端上传后做预览用）。"""
        if "/" in name or "\\" in name or name.startswith(".."):
            raise HTTPException(400, "非法文件名")
        path = Path("out/_in/uploads") / name
        if not path.exists():
            raise HTTPException(404, f"文件不存在：{name}")
        return FileResponse(path)

    # ---------- 作业 ----------

    @app.post("/api/jobs")
    def create_job(body: JobBody) -> dict:
        image = Path(body.image)
        if not image.exists():
            raise HTTPException(400, f"图片不存在：{image}")
        mask = Path(body.mask) if body.mask else None
        if mask is not None and not mask.exists():
            raise HTTPException(400, f"遮罩不存在：{mask}")

        # 参数在入队前就校验：不合规直接 400，不占用队列、不碰 GPU
        from ..engine.schema import ParamError, resolve

        workflow = None
        for path in sorted(workflow_dir.glob("*.yaml")):
            candidate = load_workflow(path)
            if candidate.id == body.workflow or path.stem == body.workflow:
                workflow = candidate
                break
        if workflow is None:
            raise HTTPException(400, f"没有这个工作流：{body.workflow}")
        try:
            resolve(workflow, body.params)
        except ParamError as exc:
            raise HTTPException(400, f"参数错误：{exc}") from exc
        if workflow.requires.get("mask") and mask is None:
            raise HTTPException(400, f"工作流 {workflow.ref} 需要遮罩（mask 字段）")

        # 准入检查：不合格的图立刻拒绝，不让它排队等 80 秒
        from ..engine.runner import preflight

        gate = preflight(workflow, image)
        if gate is not None and not gate.passed:
            raise HTTPException(400, f"照片不合格：{gate.reason}")

        job_id = worker.submit(JobRequest(
            workflow_id=workflow.id, image=image, mask=mask,
            params=body.params, seed=body.seed,
        ))
        return {"job_id": job_id, "status": "pending"}

    @app.get("/api/jobs")
    def list_jobs(limit: int = 30) -> dict:
        return {"jobs": store.list(limit=max(1, min(limit, 200)))}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = store.get(job_id)
        if not job:
            raise HTTPException(404, f"作业不存在：{job_id}")
        job_dir = out_dir / job_id
        files = [p.name for p in sorted(job_dir.iterdir()) if p.is_file()] if job_dir.exists() else []
        return {"job": job, "files": files}

    @app.get("/api/jobs/{job_id}/files/{name}")
    def get_file(job_id: str, name: str) -> FileResponse:
        if "/" in name or "\\" in name or name.startswith(".."):
            raise HTTPException(400, "非法文件名")
        path = out_dir / job_id / name
        if not path.exists():
            raise HTTPException(404, f"文件不存在：{name}")
        return FileResponse(path)

    return app
