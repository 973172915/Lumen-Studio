# lumen_idphoto（ComfyUI 自定义节点）

在 ComfyUI 里**一键出合规证件照**：按人脸框构图裁剪 → 规格化（一寸/二寸，300dpi）→ 6 条合规校验。

## 为什么需要它

ComfyUI 没有"按人脸占比裁剪"的节点，手动配「缩放图像」只能拉伸，做不到：

- 脸占画面 50%
- 头顶留白 11%
- 输出 295×413 @300dpi
- 出片后自动跑 6 条合规检查

## 安装

1. 把本目录复制到 ComfyUI 的 ``custom_nodes/`` 下；
2. ComfyUI 的 python 需要：``pip install "opencv-python-headless<5"``（人脸检测）；
3. 设置环境变量 ``LUMEN_REPO`` 指向 lumen 仓库（默认 ``F:\portfolio\lumen``），
   节点会复用仓库里的 ``configs/idphoto.yaml``、``lumen/spec``、``lumen/compliance``
   ——**规格只有一份，节点和引擎不会跑偏**；
4. 重启 ComfyUI，节点出现在 ``lumen`` 分类：**Lumen 证件照出片**。

## 参数

| 参数 | 说明 |
|---|---|
| image | 已经抠好图、填好底色的图像（接 Lumen 抠图 的 IMAGE） |
| size | one_inch / small_two / two_inch |
| bg | white / gray / blue / red（与 idphoto.yaml 一致，用于校验） |
| save_jpg | enable 时会把证件照存到 ``output/lumen/idphoto/``，并写一份同名 .txt 报告 |

## 输出

- ``IMAGE``：295×413（或对应规格）的证件照，可继续接「保存图像」
- ``STRING``：合规报告文本（分数 + 6 条明细）

## 实测

- 536×536 输入 → 295×413 输出，耗时 **2.8 秒**
- 合规 100 分：背景覆盖率 100% / 人脸占比 0.50 / 头顶留白 0.11 / 清晰度 120 / 背景无阴影 / 人物反差 151
