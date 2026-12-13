@echo off
setlocal EnableExtensions

REM ============================================================================
REM PySubchannel - Executor Local da Validacao OECD/NEA PSBT
REM Modelo de referencia: Imke & Sanchez (2012) - SUBCHANFLOW vs. PSBT
REM ============================================================================
REM
REM Modos de uso (Prompt de Comando, PowerShell ou duplo clique):
REM   run_psbt_validation.bat               -> Executa TODAS as secoes (3.1 a 3.6) + graficos
REM   run_psbt_validation.bat quick         -> Execucao rapida (~45 s: secoes 3.1, 3.3, 3.4 e 3.6)
REM   run_psbt_validation.bat 3.1,3.3       -> Executa apenas as secoes informadas
REM   run_psbt_validation.bat plots-only    -> Regera apenas os graficos (SVG/PNG)
REM   run_psbt_validation.bat help          -> Exibe esta ajuda
REM
REM Opcoes extras podem ser passadas apos o modo, por exemplo:
REM   run_psbt_validation.bat all --beta 0.06 --workers 4 --no-png
REM   run_psbt_validation.bat all --overwrite-baseline
REM
REM Nota de versionamento:
REM   - A linha de base da versao 0.2.0 esta congelada em results\v0.2.0\.
REM   - Ao rodar na propria v0.2.0, a saida vai para results\local_run\ para
REM     proteger a baseline oficial. Em versoes futuras (v0.3.0+), a saida e
REM     salva automaticamente em results\v<versao>\ e comparada com a v0.2.0.
REM ============================================================================

chcp 65001 >nul 2>&1

REM Resolve caminhos relativos a este script (funciona de qualquer pasta)
set "PSBT_DIR=%~dp0"
if "%PSBT_DIR:~-1%"=="\" set "PSBT_DIR=%PSBT_DIR:~0,-1%"
for %%I in ("%PSBT_DIR%\..\..") do set "REPO_ROOT=%%~fI"

REM 1. Selecionar o interpretador Python (.venv do projeto ou Python do PATH)
set "PYTHON_EXE="
if exist "%REPO_ROOT%\.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%REPO_ROOT%\.venv\Scripts\python.exe"
) else (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined PYTHON_EXE set "PYTHON_EXE=%%P"
    )
)

if not defined PYTHON_EXE (
    echo [ERRO] Interpretador Python nao encontrado.
    echo        Crie o ambiente virtual na raiz do repositorio:
    echo          python -m venv .venv
    echo          .venv\Scripts\pip install -e ".[dev]"
    set "EXIT_CODE=1"
    goto :finish
)

REM 2. Interpretar modo de execucao (primeiro argumento)
set "HAD_ARGS=1"
set "MODE=%~1"
if "%MODE%"=="" (
    set "MODE=all"
    set "HAD_ARGS=0"
)

if /i "%MODE%"=="help" goto :show_help
if /i "%MODE%"=="-h" goto :show_help
if /i "%MODE%"=="--help" goto :show_help

REM Coleta argumentos opcionais adicionais (%2 em diante)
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
echo  PySubchannel - Campanha de Validacao OECD/NEA PSBT
echo  Repositorio : %REPO_ROOT%
echo  Python      : %PYTHON_EXE%
echo  Modo        : %MODE%
echo ============================================================================
echo.

REM 3. Executar modo escolhido
if /i "%MODE%"=="plots-only" (
    echo [ETAPA] Regenerando graficos comparativos a partir dos resultados salvos...
    set "TARGET_RESULTS=%PSBT_DIR%\results\local_run\validation_results.json"
    if not exist "%PSBT_DIR%\results\local_run\validation_results.json" (
        set "TARGET_RESULTS=%PSBT_DIR%\results\v0.2.0\validation_results.json"
    )
    "%PYTHON_EXE%" -u "%PSBT_DIR%\scripts\plot_validation.py" ^
        --results "%TARGET_RESULTS%" ^
        --dataset "%PSBT_DIR%\data\psbt_reference_dataset.json" ^
        %EXTRA_ARGS%
    set "EXIT_CODE=%ERRORLEVEL%"
    goto :finish
)

echo [ETAPA 1/2] Executando simulacoes PSBT (secoes: %MODE%)...
echo             Tabela IAPWS-IF97 carregada diretamente de data\iapws_psbt_full.npz
echo             (execucao offline sem exigir CoolProp instalado).
echo.
"%PYTHON_EXE%" -u "%PSBT_DIR%\scripts\run_validation.py" ^
    --sections "%MODE%" ^
    --dataset "%PSBT_DIR%\data\psbt_reference_dataset.json" ^
    --fluid-table "%PSBT_DIR%\data\iapws_psbt_full.npz" ^
    --compare-baseline "%PSBT_DIR%\results\v0.2.0\summary.json" ^
    %EXTRA_ARGS%
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo [CONCLUIDO] Validacao e graficos gerados com sucesso!
    echo             Baseline oficial v0.2.0 : %PSBT_DIR%\results\v0.2.0\
    echo             Resultados desta rodada : %PSBT_DIR%\results\
) else (
    echo [ERRO] A validacao terminou com codigo de erro %EXIT_CODE%.
)
goto :finish

:show_help
echo.
echo Uso: run_psbt_validation.bat [MODO] [OPCOES EXTRAS]
echo.
echo Modos disponiveis:
echo   all         Executa todas as secoes (3.1 a 3.6) + graficos + comparativo (~6-10 min)
echo   quick       Executa subconjunto rapido (3.1, 3.3, 3.4 e 3.6) (~45 s)
echo   3.1,3.3     Lista personalizada de secoes separadas por virgula (3.1..3.6)
echo   plots-only  Regera apenas os graficos SVG/PNG sem reexecutar simulacoes
echo   help        Mostra esta mensagem
echo.
echo Opcoes extras uteis:
echo   --beta 0.06             Coeficiente de mistura turbulenta (padrao: 0.06)
echo   --workers 4             Processos paralelos na Secao 3.5 DNB (0 = auto)
echo   --output-dir PASTA      Salva saidas em uma pasta especifica
echo   --skip-plots            Nao gera graficos ao final
echo   --no-png                Gera apenas SVGs (sem converter para PNG)
echo   --rebuild-fluid-table   Regera tabela IAPWS-IF97 via CoolProp
echo.
set "EXIT_CODE=0"

:finish
REM Pausa apenas se aberto sem argumentos via duplo clique no Windows Explorer
if "%HAD_ARGS%"=="0" (
    echo %cmdcmdline% | find /i "%~f0" >nul 2>&1
    if not errorlevel 1 (
        echo.
        pause
    )
)
exit /b %EXIT_CODE%
