"""从 ComfyUI 输出的 PNG 里读回执行用的 API 工作流，检查连线与参数。"""

import json
import struct
import sys
from pathlib import Path


def read_png_text(path: Path) -> dict[str, str]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "不是 PNG"
    pos = 8
    out: dict[str, str] = {}
    while pos < len(data):
        length = struct.unpack(">I", data[pos:pos + 4])[0]
        ctype = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        if ctype in (b"tEXt", b"iTXt"):
            key, _, val = body.partition(b"\x00")
            out[key.decode("latin-1")] = val.decode("utf-8", "replace")
        pos += 12 + length
    return out


def main(path_str: str) -> None:
    p = Path(path_str)
    texts = read_png_text(p)
    print("PNG 内嵌字段:", list(texts.keys()))
    raw = texts.get("prompt")
    if not raw:
        print("没有 prompt 字段")
        return
    graph = json.loads(raw)
    print(f"\n节点数: {len(graph)}\n")
    for nid, node in graph.items():
        cls = node.get("class_type")
        title = (node.get("_meta") or {}).get("title", "")
        ins = node.get("inputs", {})
        shown = {}
        for k, v in ins.items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                shown[k] = f"<- node {v[0]}.{v[1]}"
            elif isinstance(v, str) and len(v) > 60:
                shown[k] = v[:60] + "…"
            else:
                shown[k] = v
        print(f"[{nid}] {cls}  title={title!r}")
        for k, v in shown.items():
            print(f"      {k}: {v}")
        print()


if __name__ == "__main__":
    main(sys.argv[1])
