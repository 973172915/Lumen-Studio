@echo off
chcp 65001 >nul
echo 正在停止 lumen Web (8077) ...
set FOUND=0
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8077" ^| findstr "LISTENING"') do (
    taskkill /F /PID %%a >nul 2>&1
    echo   已结束进程 %%a
    set FOUND=1
)
if "%FOUND%"=="0" echo   8077 端口没有在监听的进程（可能本来就没启动）
echo.
echo 完成。按任意键关闭窗口。
pause >nul
