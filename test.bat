@echo off
chcp 65001 > nul
REM =====================================
REM KADX Recipe RAG Test (Windows)
REM =====================================

echo Starting KADX Recipe RAG system test...
echo.

REM Activate virtual environment
if exist venv (
    call venv\Scripts\activate
) else (
    echo ERROR: Virtual environment not found! Please run setup.bat first.
    pause
    exit /b 1
)

REM Test RAG system
echo Testing RAG system...
python rag_system.py

echo.
echo Test completed!
echo If no issues, start the server with run.bat
echo.

pause