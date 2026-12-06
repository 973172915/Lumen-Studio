"""参数校验：不合规的参数挡在 GPU 之前。"""

from .registry import ParamSpec, Workflow


class ParamError(ValueError):
    """用户传的参数不合法。"""


def coerce(spec: ParamSpec, raw):
    if spec.type == "int":
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise ParamError(f"{spec.name} 需要整数，收到 {raw!r}")
    elif spec.type == "float":
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise ParamError(f"{spec.name} 需要数字，收到 {raw!r}")
    elif spec.type == "text":
        value = "" if raw is None else str(raw)
        if len(value) > 400:
            raise ParamError(f"{spec.name} 太长（{len(value)} > 400 字符）")
        return value.strip()
    elif spec.type == "enum":
        value = str(raw)
        if spec.values and value not in spec.values:
            raise ParamError(f"{spec.name} 只能是 {spec.values}，收到 {value!r}")
    else:
        value = str(raw)

    if spec.min is not None and isinstance(value, (int, float)) and value < spec.min:
        raise ParamError(f"{spec.name}={value} 低于下限 {spec.min}")
    if spec.max is not None and isinstance(value, (int, float)) and value > spec.max:
        raise ParamError(f"{spec.name}={value} 高于上限 {spec.max}")
    return value


def resolve(workflow: Workflow, overrides: dict) -> dict:
    """默认值 + 覆盖值，全部过校验；未知参数名直接报错。"""
    unknown = set(overrides) - set(workflow.params)
    if unknown:
        raise ParamError(f"未知参数：{sorted(unknown)}；可用：{sorted(workflow.params)}")

    out = {}
    for name, spec in workflow.params.items():
        out[name] = coerce(spec, overrides.get(name, spec.default))
    return out