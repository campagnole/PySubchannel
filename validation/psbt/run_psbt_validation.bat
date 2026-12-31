@echo off
setlocal EnableExtensions

REM ============================================================================
REM PySubchannel - Local OECD/NEA PSBT Validation Runner
REM Reference model: Imke & Sanchez (2012) - SUBCHANFLOW vs. PSBT
REM ============================================================================
REM
REM Usage modes (Command Prompt, PowerShell, or double-click):
REM   run_psbt_validation.bat               -> Runs ALL sections (3.1 to 3.6) + plots
REM   run_psbt_validation.bat quick         -> Quick run (~45 s: sections 3.1, 3.3, 3.4, and 3.6)
REM   run_psbt_validation.bat 3.1,3.3       -> Runs only the specified sections
REM   run_psbt_validation.bat plots-only    -> Regenerates plots only (SVG/PNG)
REM   run_psbt_validation.bat help          -> Displays this help message
REM
REM Extra options can be passed after the mode, for example:
REM   run_psbt_validation.bat all --beta 0.06 --workers 4 --no-png
REM   run_psbt_validation.bat all --overwrite-baseline
REM
REM Versioning note:
REM   - The reference baseline is frozen in results\v0.4.0\.
REM   - Results from local runs are compared against results\v0.4.0\summary.json.
REM ============================================================================

chcp 65001 >nul 2>&1

REM Resolve paths relative to this script (works from any directory)
set "PSBT_DIR=%~dp0"
if "%PSBT_DIR:~-1%"=="\" set "PSBT_DIR=%PSBT_DIR:~0,-1%"
for %%I in ("%PSBT_DIR%\..\..") do set "REPO_ROOT=%%~fI"

REM 1. Select the Python interpreter (project .venv or Python from PATH)
set "PYTHON_EXE="
if exist "%REPO_ROOT%\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"
) else (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined PYTHON_EXE set "PYTHON_EXE=%%P"
    )
)

if not defined PYTHON_EXE (
    echo [ERROR] Python interpreter not found.
    echo         Create the virtual environment at the repository root:
    echo           python -m venv .venv
    echo           .venv\Scripts\pip install -e ".[dev]"
    set "EXIT_CODE=1"
    goto :finish
)

REM 2. Parse execution mode (first argument)
set "HAD_ARGS=1"
set "MODE=%~1"
if "%MODE%"=="" (
    set "MODE=all"
    set "HAD_ARGS=0"
)

if /i "%MODE%"=="help" goto :show_help
if /i "%MODE%"=="-h" goto :show_help
if /i "%MODE%"=="--help" goto :show_help

REM Collect additional optional arguments (%2 onward)
set "EXTRA_ARGS="
if not "%~1"=="" shift
:collect_args
if "%~1"=="" goto :args_done
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto :collect_args
:args_done

echo.
echo ============================================================================
echo  PySubchannel - OECD/NEA PSBT Validation Campaign
echo  Repository : %REPO_ROOT%
echo  Python     : %PYTHON_EXE%
echo  Mode       : %MODE%
echo ============================================================================
echo.

REM 3. Execute selected mode
if /i "%MODE%"=="plots-only" (
    echo [STEP] Regenerating comparison plots from saved results...
    set "TARGET_RESULTS=%PSBT_DIR%\results\local_run\validation_results.json"
    if not exist "%PSBT_DIR%\results\local_run\validation_results.json" (
        set "TARGET_RESULTS=%PSBT_DIR%\results\v0.4.0\validation_results.json"
    )
    "%PYTHON_EXE%" -u "%PSBT_DIR%\scripts\plot_validation.py" ^
        --results "%TARGET_RESULTS%" ^
        --dataset "%PSBT_DIR%\data\psbt_reference_dataset.json" ^
        %EXTRA_ARGS%
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :finish
)

echo [STEP 1/2] Running PSBT simulations (sections: %MODE%)...
echo            IAPWS-IF97 table loaded directly from data\iapws_psbt_full.npz
echo            (offline execution without requiring CoolProp installed).
echo.
"%PYTHON_EXE%" -u "%PSBT_DIR%\scripts\run_validation.py" ^
    --sections "%MODE%" ^
    --dataset "%PSBT_DIR%\data\psbt_reference_dataset.json" ^
    --fluid-table "%PSBT_DIR%\data\iapws_psbt_full.npz" ^
    --compare-baseline "%PSBT_DIR%\results\v0.4.0\summary.json" ^
    %EXTRA_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo [DONE] Validation and plots generated successfully!
    echo        Reference baseline       : %PSBT_DIR%\results\v0.4.0\
    echo        Results from this run    : %PSBT_DIR%\results\
) else (
    echo [ERROR] Validation terminated with exit code %EXIT_CODE%.
)
goto :finish

:show_help
echo.
echo Usage: run_psbt_validation.bat [MODE] [EXTRA OPTIONS]
echo.
echo Available modes:
echo   all         Runs all sections (3.1 to 3.6) + plots + comparison (~6-10 min)
echo   quick       Runs quick subset (3.1, 3.3, 3.4, and 3.6) (~45 s)
echo   3.1,3.3     Custom comma-separated list of sections (3.1..3.6)
echo   plots-only  Regenerates SVG/PNG plots only without rerunning simulations
echo   help        Shows this message
echo.
echo Useful extra options:
echo   --beta 0.06             Turbulent mixing coefficient (default: 0.06)
echo   --workers 4             Parallel processes in Section 3.5 DNB (0 = auto)
echo   --output-dir FOLDER     Saves outputs to a specific folder
echo   --skip-plots            Skips plot generation at the end
echo   --no-png                Generates SVGs only (without converting to PNG)
echo   --rebuild-fluid-table   Rebuilds IAPWS-IF97 table via CoolProp
echo.
set "EXIT_CODE=0"

:finish
REM Pause only when launched without arguments via double-click in Windows Explorer
if "%HAD_ARGS%"=="0" (
    echo %cmdcmdline% | find /i "%~f0" >nul 2>&1
    if not errorlevel 1 (
        echo.
        pause
    )
)
exit /b %EXIT_CODE%
