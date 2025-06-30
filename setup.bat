@echo off
chcp 65001 > nul

echo ========================================
echo    KADX Recipe RAG - Universal Setup
echo ========================================
echo.

REM Find Python automatically with multiple methods
set "PYTHON_EXE="

echo Searching for Python installation...

REM Method 1: Check common installation paths
for %%p in (
    "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python312\python.exe"
    "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python311\python.exe"
    "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python310\python.exe"
    "C:\Users\%USERNAME%\AppData\Local\Programs\Python\Python39\python.exe"
    "C:\Python312\python.exe"
    "C:\Python311\python.exe"
    "C:\Python310\python.exe"
    "C:\Python39\python.exe"
    "C:\Program Files\Python312\python.exe"
    "C:\Program Files\Python311\python.exe"
    "C:\Program Files\Python310\python.exe"
    "C:\Program Files (x86)\Python312\python.exe"
    "C:\Program Files (x86)\Python311\python.exe"
    "C:\Program Files (x86)\Python310\python.exe"
) do (
    if exist "%%~p" (
        set "PYTHON_EXE=%%~p"
        echo Found Python: %%~p
        goto :found_python
    )
)

REM Method 2: Try py launcher
echo Trying Python launcher...
py --version >nul 2>&1
if %errorlevel% equ 0 (
    for /f "tokens=*" %%i in ('py -c "import sys; print(sys.executable)" 2^>nul') do (
        set "PYTHON_EXE=%%i"
        echo Found Python via launcher: %%i
        goto :found_python
    )
)

REM Method 3: Try PATH
echo Trying Python from PATH...
python --version >nul 2>&1
if %errorlevel% equ 0 (
    for /f "tokens=*" %%i in ('python -c "import sys; print(sys.executable)" 2^>nul') do (
        set "PYTHON_EXE=%%i"
        echo Found Python from PATH: %%i
        goto :found_python
    )
)

REM Method 4: Try where command
echo Trying where command...
for /f "tokens=*" %%i in ('where python 2^>nul') do (
    set "PYTHON_EXE=%%i"
    echo Found Python with where: %%i
    goto :found_python
)

echo.
echo ERROR: Python not found!
echo.
echo Please install Python 3.8+ from:
echo https://python.org/downloads/
echo.
echo Make sure to check "Add Python to PATH" during installation.
echo.
pause
exit /b 1

:found_python
echo.
echo Using Python: %PYTHON_EXE%
"%PYTHON_EXE%" --version
if %errorlevel% neq 0 (
    echo ERROR: Python is not working properly!
    pause
    exit /b 1
)

REM Check Python version
for /f "tokens=2" %%v in ('"%PYTHON_EXE%" --version 2^>^&1') do set PYTHON_VERSION=%%v
echo Python version: %PYTHON_VERSION%

REM Clean and create virtual environment
echo.
echo Setting up virtual environment...
if exist venv (
    echo Removing existing virtual environment...
    rmdir /s /q venv
    timeout /t 1 /nobreak > nul
)

echo Creating new virtual environment...
"%PYTHON_EXE%" -m venv venv
if %errorlevel% neq 0 (
    echo ERROR: Failed to create virtual environment!
    echo.
    echo This might be due to:
    echo   - Insufficient permissions
    echo   - Antivirus software interference
    echo   - Python installation issues
    echo.
    pause
    exit /b 1
)

REM Verify virtual environment
if not exist "venv\Scripts\python.exe" (
    echo ERROR: Virtual environment was not created properly!
    pause
    exit /b 1
)

echo Virtual environment created successfully!

REM Install packages
echo.
echo Installing packages...
call venv\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing core packages...
pip install fastapi uvicorn python-dotenv requests pandas

echo Installing AI packages...
pip install langchain
pip install langchain-upstage  
pip install langchain-pinecone
pip install pinecone

echo.
echo Verifying AI package installation...
python -c "import langchain; print('✅ langchain: OK')" 2>nul || echo "❌ langchain: FAILED"
python -c "from langchain_upstage import ChatUpstage; print('✅ langchain-upstage: OK')" 2>nul || echo "❌ langchain-upstage: FAILED"  
python -c "from langchain_pinecone import PineconeVectorStore; print('✅ langchain-pinecone: OK')" 2>nul || echo "❌ langchain-pinecone: FAILED"
python -c "from pinecone import Pinecone; print('✅ pinecone: OK')" 2>nul || echo "❌ pinecone: FAILED"

echo.
echo Creating configuration files...

REM Create .env file
if not exist .env (
    (
        echo # KADX Recipe RAG Environment Variables
        echo UPSTAGE_API_KEY=up_cthSHtyz4AkckUr2vH6mYlUh38wBN
        echo PINECONE_API_KEY=pcsk_41X3Kz_Gxcess3rKA1GNSw9HZXRkpLW3zRoi9i7KdPbKfvWC4xfuidE8bwfQ6FCWLDUNhx
        echo HOST=127.0.0.1
        echo PORT=8000
        echo CSV_FILE_PATH=.\data\241226.csv
        echo DEBUG=True
        echo RELOAD=True
    ) > .env
    echo .env file created!
)

REM Create data directory
if not exist data (
    mkdir data
    echo data directory created!
)

echo.
echo ========================================
echo Universal setup completed successfully!
echo ========================================
echo.
echo System Information:
echo   Python: %PYTHON_EXE%
echo   Version: %PYTHON_VERSION%
echo   Virtual Environment: %CD%\venv
echo   Username: %USERNAME%
echo   Computer: %COMPUTERNAME%
echo.
echo Next steps:
echo   1. Edit .env file with your API keys:
echo      - Get Upstage key: https://console.upstage.ai/
echo      - Get Pinecone key: https://app.pinecone.io/
echo   2. Copy 241226.csv to data folder
echo   3. Run the server: run.bat
echo.
echo IMPORTANT: Please replace 'your_upstage_api_key_here' and 
echo 'your_pinecone_api_key_here' with your actual API keys in .env file!
echo.
echo Manual activation:
echo   venv\Scripts\activate
echo   python main.py
echo.

pause