@echo off
setlocal EnableExtensions EnableDelayedExpansion
echo ========================================
echo 启动语音转图片 AI 应用
echo ========================================
echo.

rem 默认使用 FULL 模式：加载真实 AI 模型
if "%AI_MODE%"=="" set "AI_MODE=full"

rem 选择合适的 Python (优先 venv，其次 py 启动器指定版本，最后才用 python)
set "PYTHON_EXE="
set "PYTHON_ARGS="

if exist "%~dp0venv\Scripts\python.exe" (
	set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
) else if exist "%~dp0python_server\venv\Scripts\python.exe" (
	set "PYTHON_EXE=%~dp0python_server\venv\Scripts\python.exe"
) else (
	where py >nul 2>nul
	if not errorlevel 1 (
		for %%V in (3.11 3.10 3.9 3.8) do (
			py -%%V -c "import sys; assert sys.version_info[:2] >= (3,8) and sys.version_info[:2] <= (3,11)" >nul 2>nul
			if not errorlevel 1 (
				set "PYTHON_EXE=py"
				set "PYTHON_ARGS=-%%V"
				goto :PY_FOUND
			)
		)
	)
)

:PY_FOUND
if not defined PYTHON_EXE (
	set "PYTHON_EXE=python"
)

echo [1/3] 检查Python服务...
start "Python AI Server" cmd /c "set AI_MODE=%AI_MODE% && "%PYTHON_EXE%" %PYTHON_ARGS% app.py"

timeout /t 3 /nobreak >nul

echo [2/3] 启动前端和Node.js服务...
start "Frontend & Node Server" cmd /k "cd /d %~dp0 && npm run dev"

echo.
echo ========================================
echo 服务启动完成!
echo ========================================
echo.
echo 前端界面: http://localhost:3000
echo Python AI服务: http://localhost:5001
echo Node.js服务: http://localhost:5000
echo.
echo 按任意键关闭此窗口...
pause >nul

endlocal
