"""项目异常层级。"""


class LumenError(Exception):
    """所有项目异常的基类。"""


class BackendError(LumenError):
    """后端（ComfyUI）返回错误。"""


class BackendUnavailable(BackendError):
    """后端没启动、端口不通。"""
