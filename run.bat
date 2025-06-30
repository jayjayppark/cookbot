@echo off
chcp 65001 > nul
REM =====================================
REM KADX Recipe RAG Server Start (Windows)
REM =====================================

echo Starting KADX Recipe RAG server...
echo.

REM Check virtual environment
if not exist venv (
    echo ERROR: Virtual environment not found!
    echo Please run setup.bat first.
    pause
    exit /b 1
)

REM Check .env file
if not exist .env (
    echo ERROR: .env file not found!
    echo Please run setup.bat first and configure .env file.
    pause
    exit /b 1
)

REM Check data file
if not exist data\241226.csv (
    echo ERROR: Data file not found!
    echo Please copy 241226.csv file to data folder.
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

REM Start server
echo Starting server...
echo.
echo Server Information:
echo    • API Documentation: http://localhost:8000/docs
echo    • Health Check: http://localhost:8000/health
echo    • Main Page: http://localhost:8000/
echo.
echo Press Ctrl+C to stop the server.
echo.

python main.py

echo.
echo Server stopped.
pause