"""后台 worker：一个队列 + 单线程。

并发默认 1：单卡跑扩散，并发只会让显存打架、p95 变差。要快就排队分片，别加线程。
"""

from __future__ import annotations

import queue
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..engine.comfy_client import ComfyClient
from ..engine.registry import load_workflow
from ..engine.runner import run as run_job
from ..logging import get_logger

log = get_logger(__name__)


@dataclass
class JobRequest:
    workflow_id: str
    image: Path
    mask: Path | None = None
    params: dict = field(default_factory=dict)
    seed: int = 12345


class Worker:
    def __init__(self, *, workflow_dir: Path, out_dir: Path, store, comfy_url: str,
                 timeout_s: float = 1800, concurrency: int = 1) -> None:
        self.workflow_dir = Path(workflow_dir)
        self.out_dir = Path(out_dir)
        self.store = store
        self.comfy_url = comfy_url
        self.timeout_s = timeout_s
        self.concurrency = max(1, concurrency)
        self._queue: "queue.Queue[tuple[str, JobRequest]]" = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()

    # ---------- 生命周期 ----------

    def start(self) -> None:
        if self._threads:
            return
        for i in range(self.concurrency):
            t = threading.Thread(target=self._loop, name=f"lumen-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        log.info("worker 启动（并发 %d）", self.concurrency)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=timeout)
        self._threads.clear()

    # ---------- 提交 ----------

    def submit(self, req: JobRequest) -> str:
        job_id = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        self.store.create(
            job_id,
            workflow=req.workflow_id,
            params=req.params,
            image=str(req.image),
            mask=str(req.mask) if req.mask else None,
        )
        self._queue.put((job_id, req))
        return job_id

    def pending(self) -> int:
        return self._queue.qsize()

    # ---------- 执行 ----------

    def _workflow(self, workflow_id: str):
        for path in self.workflow_dir.glob("*.yaml"):
            wf = load_workflow(path)
            if wf.id == workflow_id or path.stem == workflow_id:
                return wf
        raise FileNotFoundError(f"没有这个工作流：{workflow_id}")

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id, req = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            started = time.time()
            self.store.update(job_id, status="running")
            try:
                workflow = self._workflow(req.workflow_id)
                client = ComfyClient(base_url=self.comfy_url, job_timeout_s=self.timeout_s)
                trace, dest = run_job(
                    client, workflow, req.image, req.params,
                    self.out_dir / job_id, seed=req.seed, mask=req.mask, job_id=job_id,
                )
                artifacts = {"image": str(dest)} if dest else {}
                artifacts.update(getattr(trace, "artifacts", {}) or {})

                # 把后处理产物（证件照 jpg、相纸、报告）拷进作业目录，
                # 这样网页能直接列出/展示成品，而不是只看到中间图
                job_dir = self.out_dir / job_id
                job_dir.mkdir(parents=True, exist_ok=True)
                for value in list(artifacts.values()):
                    if not isinstance(value, str):
                        continue
                    src = Path(value)
                    if src.is_file() and src.parent != job_dir:
                        try:
                            shutil.copy2(src, job_dir / src.name)
                        except OSError:
                            log.warning("拷贝产物失败：%s", src)

                trace_path = trace.save(job_dir / "trace.json")
                artifacts["trace"] = str(trace_path)
                self.store.update(
                    job_id,
                    status="succeeded" if trace.outcome == "ok" else "failed",
                    artifacts=artifacts,
                    trace=trace.__dict__,
                    error_class=trace.error_class,
                    error=trace.error,
                    seconds=time.time() - started,
                )
            except Exception as exc:  # 防御：worker 不能死
                log.exception("作业异常：%s", exc)
                self.store.update(job_id, status="failed", error_class="worker_error",
                                  error=f"{type(exc).__name__}: {exc}",
                                  seconds=time.time() - started)
            finally:
                self._queue.task_done()
