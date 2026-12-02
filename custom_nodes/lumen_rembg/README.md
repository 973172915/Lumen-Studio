# lumen_rembg（ComfyUI 自定义节点）

把 rembg 包成 ComfyUI 节点，用于**自动抠图**。

## 安装

1. 把本目录复制到 ComfyUI 的 `custom_nodes/` 下；
2. 用 **ComfyUI 自己的 python** 装依赖：

.. code-block:: powershell

   & "<ComfyUI>\..\.venv\Scripts\python.exe" -m pip install rembg onnxruntime -i https://pypi.tuna.tsinghua.edu.cn/simple

3. 模型放到 `%USERPROFILE%\.u2net\isnet-general-use.onnx`（约 170MB）；
4. 重启 ComfyUI，节点出现在 `lumen` 分类下：**Lumen 抠图（rembg）**。

## 参数

| 参数 | 说明 |
|---|---|
| model | isnet-general-use（推荐）/ u2net / u2net_human_seg / isnet-anime / birefnet-general |
| alpha_matting | enable 后发丝边缘更细，但慢 2~3 倍 |
| mask_mode | background = 1 表示背景（换背景用）；foreground = 1 表示人（抠人用）|

## 输出

- `IMAGE`：抠图结果，透明处填黑（便于后续 inpaint）
- `MASK`：按 mask_mode 给出的遮罩，直接接 `VAE编码（局部重绘）` 的 mask

## 实测（Ryzen 5 5600 / CPU）

- 模型加载 0.26s，536² 抠图 **0.9~1.8s**
- 失败模式：深色头发 + 深色背景时边缘会吃进发丝 → 调 alpha_matting 或换 birefnet-general
