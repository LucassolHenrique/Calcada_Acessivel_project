@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ==============================================================
echo   Monitoramento de Acessibilidade Urbana (ODS 11 + MACVI)
echo ==============================================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Ambiente virtual .venv nao encontrado. Criando...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERRO] Falha ao criar o ambiente virtual. Verifique se o Python 3.10+ esta no PATH.
        pause
        exit /b 1
    )
    echo [2/3] Instalando dependencias de requirements.txt...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -r requirements.txt
    if errorlevel 1 (
        echo [ERRO] Falha ao instalar dependencias.
        pause
        exit /b 1
    )
)

echo [OK] Iniciando aplicacao Streamlit em http://localhost:8501 ...
echo      Pressione CTRL+C nesta janela para encerrar o servidor.
echo.

".venv\Scripts\streamlit.exe" run app.py --server.port 8501

if errorlevel 1 (
    echo.
    echo [ERRO] A aplicacao foi encerrada com erro.
    pause
)
endlocal
