@echo off
chcp 65001 >nul
cd /d F:\portfolio\lumen

echo ============================================
echo   lumen 写真馆 - 启动 Web
echo ============================================
echo.
echo [1/2] 检查 ComfyUI (8188) ...
curl -s -o nul -m 3 http://127.0.0.1:8188/system_stats
if errorlevel 1 (
    echo     [警告] ComfyUI 没启动！
    echo     请先打开 Comfy Desktop 并让它在后台运行，否则出图会失败。
    echo     仍然继续启动 Web ...
) else (
    echo     OK
)

echo.
echo [2/2] 启动 Web (8077) ...
start "" http://127.0.0.1:8077/
"F:\portfolio\portrait-studio\.venv\Scripts\python.exe" -m lumen serve --port 8077

echo.
echo Web 已停止。按任意键关闭窗口。
pause >nul
