"""ComfyUI HTTP 客户端。

只用官方 HTTP 接口（/upload/image、/prompt、/history/{id}、/view），
不依赖任何第三方封装——这样换成本地 ComfyUI、Comfy Cloud 或任何兼容实现都能用。
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Callable

import httpx

from ..errors import BackendError, BackendUnavailable
from ..logging import get_logger

log = get_logger(__name__)

ProgressFn = Callable[[float, str], None]


class ComfyClient:
    """最小可用的 ComfyUI 客户端。"""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8188",
        timeout_s: float = 30.0,
        job_timeout_s: float = 900.0,
        poll_interval_s: float = 1.0,
        client_id: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.job_timeout_s = job_timeout_s
        self.poll_interval_s = poll_interval_s
        self.client_id = client_id or uuid.uuid4().hex

    # ---------- 可用性 ----------

    def available(self) -> bool:
        try:
            with httpx.Client(timeout=min(5.0, self.timeout_s)) as c:
                r = c.get(f"{self.base_url}/system_stats")
                return r.status_code == 200
        except httpx.HTTPError:
            return False

    def require(self) -> None:
        if not self.available():
            raise BackendUnavailable(
                f"ComfyUI 不可用（{self.base_url}）。请先启动 ComfyUI，"
                f"或用 --backend mock 在无后端的情况下跑通流水线。"
            )

    # ---------- 资源 ----------

    def upload_image(self, path: Path, subdir: str = "lumen", filename: str | None = None) -> str:
        """上传输入图，返回 ComfyUI 侧的图片名（LoadImage 节点要的就是它）。

        filename 必须唯一：ComfyUI 会按节点输入缓存执行结果，
        同名文件重复上传会被判定为"输入没变"从而复用旧结果（返回上一次的图）。
        """
        path = Path(path)
        if not path.exists():
            raise BackendError(f"输入图片不存在：{path}")
        upload_name = filename or path.name
        try:
            with httpx.Client(timeout=max(self.timeout_s, 60.0)) as c:
                with path.open("rb") as fh:
                    files = {"image": (upload_name, fh, "application/octet-stream")}
                    data = {"overwrite": "true", "subfolder": subdir}
                    r = c.post(f"{self.base_url}/upload/image", files=files, data=data)
                r.raise_for_status()
                payload = r.json()
        except httpx.HTTPError as exc:
            raise BackendError(f"上传图片失败：{exc}") from exc
        name = payload.get("name")
        sub = payload.get("subfolder") or ""
        if not name:
            raise BackendError(f"上传响应缺少 name 字段：{payload}")
        return f"{sub}/{name}" if sub else name

    def view_url(self, filename: str, subfolder: str = "", folder_type: str = "output") -> str:
        from urllib.parse import urlencode

        q = urlencode({"filename": filename, "subfolder": subfolder, "type": folder_type})
        return f"{self.base_url}/view?{q}"

    def download(self, filename: str, dest: Path, subfolder: str = "", folder_type: str = "output") -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with httpx.Client(timeout=max(self.timeout_s, 120.0)) as c:
                with c.stream("GET", self.view_url(filename, subfolder, folder_type)) as r:
                    r.raise_for_status()
                    with dest.open("wb") as fh:
                        for chunk in r.iter_bytes(1 << 20):
                            fh.write(chunk)
        except httpx.HTTPError as exc:
            raise BackendError(f"下载产物失败：{exc}") from exc
        return dest

    # ---------- 模型 ----------

    def checkpoints(self) -> list[str]:
        """列出服务端可用 checkpoint。注意 Windows 上名字里是反斜杠。"""
        try:
            with httpx.Client(timeout=self.timeout_s) as c:
                r = c.get(f"{self.base_url}/object_info/CheckpointLoaderSimple")
                r.raise_for_status()
                info = r.json()
        except httpx.HTTPError as exc:
            raise BackendError(f"查询模型列表失败：{exc}") from exc
        try:
            return list(info["CheckpointLoaderSimple"]["input"]["required"]["ckpt_name"][0])
        except (KeyError, IndexError, TypeError) as exc:  # pragma: no cover
            raise BackendError(f"无法解析模型列表：{info}") from exc

    def resolve_checkpoint(self, wanted: str) -> str:
        """把配置里写的模型名解析成服务端认的名字（处理 / 与 \\ 的差异）。"""
        available = self.checkpoints()
        if wanted in available:
            return wanted
        norm = lambda s: s.replace("\\", "/").lstrip("./")  # noqa: E731
        target = norm(wanted)
        for name in available:
            if norm(name) == target:
                return name
        for name in available:
            if norm(name).endswith("/" + target.split("/")[-1]):
                return name
        raise BackendError(
            f"服务端找不到模型 {wanted!r}；可用：{available[:10]}"
        )

    # ---------- 执行 ----------

    def queue_prompt(self, workflow: dict[str, Any]) -> str:
        body = {"prompt": workflow, "client_id": self.client_id}
        try:
            with httpx.Client(timeout=self.timeout_s) as c:
                r = c.post(f"{self.base_url}/prompt", json=body)
                if r.status_code >= 400:
                    raise BackendError(f"提交工作流被拒绝（{r.status_code}）：{r.text[:500]}")
                payload = r.json()
        except httpx.HTTPError as exc:
            raise BackendError(f"提交工作流失败：{exc}") from exc
        prompt_id = payload.get("prompt_id")
        if not prompt_id:
            raise BackendError(f"提交响应缺少 prompt_id：{payload}")
        return str(prompt_id)

    def wait(self, prompt_id: str, on_progress: ProgressFn | None = None) -> dict[str, Any]:
        """阻塞等待执行完成，返回 history 条目的 outputs。"""
        deadline = time.monotonic() + self.job_timeout_s
        last_state = ""
        while time.monotonic() < deadline:
            try:
                with httpx.Client(timeout=self.timeout_s) as c:
                    r = c.get(f"{self.base_url}/history/{prompt_id}")
                    r.raise_for_status()
                    history = r.json()
            except httpx.HTTPError as exc:
                raise BackendError(f"轮询执行状态失败：{exc}") from exc

            entry = history.get(prompt_id)
            if entry:
                status = entry.get("status", {})
                state = str(status.get("status_str") or status.get("completed") or "")
                if state != last_state:
                    last_state = state
                    if on_progress:
                        on_progress(0.9, f"ComfyUI 状态：{state or 'running'}")
                if status.get("status_str") == "error" or status.get("completed") is False and status.get("status_str") == "error":
                    raise BackendError(f"ComfyUI 执行失败：{status}")
                if status.get("completed", True) and entry.get("outputs"):
                    if on_progress:
                        on_progress(1.0, "ComfyUI 执行完成")
                    return entry["outputs"]
                if status.get("status_str") == "success" and entry.get("outputs"):
                    return entry["outputs"]
            time.sleep(self.poll_interval_s)
        raise BackendError(f"ComfyUI 执行超时（>{self.job_timeout_s}s）：prompt_id={prompt_id}")

    def run(
        self,
        workflow: dict[str, Any],
        *,
        output_node: str,
        dest: Path,
        on_progress: ProgressFn | None = None,
    ) -> Path:
        """提交 + 等待 + 下载第一个输出文件，一步到位。"""
        prompt_id = self.queue_prompt(workflow)
        if on_progress:
            on_progress(0.1, f"已提交，prompt_id={prompt_id}")
        outputs = self.wait(prompt_id, on_progress)
        images = outputs.get(output_node, {}).get("images") or []
        if not images:
            raise BackendError(f"输出节点 {output_node} 没有产出：{list(outputs)}")
        first = images[0]
        return self.download(first["filename"], dest, first.get("subfolder", ""), first.get("type", "output"))

    def free_memory(self) -> None:
        """跑完释放显存，批量作业时很有必要。"""
        try:
            with httpx.Client(timeout=5.0) as c:
                c.post(f"{self.base_url}/free", json={"unload_models": True, "free_memory": True})
        except httpx.HTTPError:  # pragma: no cover - 尽力而为
            log.debug("释放显存失败，忽略")
