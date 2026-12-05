"""项目异常层级。"""


class LumenError(Exception):
    """所有项目异常的基类。"""


class BackendError(LumenError):
    """后端（ComfyUI）返回错误。"""


class BackendUnavailable(BackendError):
    """后端没启动、端口不通。"""


class InputRejected(LumenError):
    """输入不满足准入条件（在跑图之前拦下，不浪费 GPU 时间）。"""

    def __init__(self, reason: str, report: dict | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.report = report or {}
