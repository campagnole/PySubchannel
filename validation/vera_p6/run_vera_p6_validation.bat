@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "REPO_ROOT=%SCRIPT_DIR%..\.."
set "PY=%REPO_ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

set "CMD=%~1"
if "%CMD%"=="" set "CMD=surrogate"

if /I "%CMD%"=="standalone" (
    "%PY%" "%SCRIPT_DIR%scripts\validate_vera_p6.py" --mode standalone --outdir "%SCRIPT_DIR%results\local_run\standalone"
    goto :end
)
if /I "%CMD%"=="surrogate" (
    "%PY%" "%SCRIPT_DIR%scripts\validate_vera_p6.py" --mode surrogate --outdir "%SCRIPT_DIR%results\local_run\surrogate"
    goto :end
)
if /I "%CMD%"=="docker-smoke" (
    "%PY%" "%SCRIPT_DIR%scripts\validate_vera_p6.py" --mode docker --quarter-symmetry --particles 5000 --batches 40 --inactive 15 --max-iterations 3 --run-dir "%REPO_ROOT%\test_case_2b_coupled_run" --outdir "%SCRIPT_DIR%results\local_run\docker_smoke"
    goto :end
)
if /I "%CMD%"=="docker-full" (
    "%PY%" "%SCRIPT_DIR%scripts\validate_vera_p6.py" --mode docker --quarter-symmetry --particles 2000000 --batches 500 --inactive 200 --max-iterations 12 --run-dir "%REPO_ROOT%\test_case_2b_coupled_run" --outdir "%SCRIPT_DIR%results\local_run\docker_full"
    goto :end
)
if /I "%CMD%"=="from-dir" (
    "%PY%" "%SCRIPT_DIR%scripts\validate_vera_p6.py" --run-dir "%~2" --outdir "%SCRIPT_DIR%results\local_run\from_dir"
    goto :end
)

echo Usage: %~nx0 [standalone^|surrogate^|docker-smoke^|docker-full^|from-dir ^<folder^>]
exit /b 1

:end
exit /b %ERRORLEVEL%
