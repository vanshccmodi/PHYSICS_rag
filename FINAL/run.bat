@echo off
echo ========================================
echo   BookBrain AI - Quick Launch
echo ========================================
echo.

REM Check if virtual environment exists
if not exist "..\\.venv\\Scripts\\activate.bat" (
    echo Virtual environment not found!
    echo Please run setup.bat first or activate your venv manually.
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call "..\\.venv\\Scripts\\activate.bat"

REM Check if .env exists
if not exist "..\\.env" (
    echo.
    echo WARNING: .env file not found in parent directory!
    echo Please create ../.env with your GROQ_API_KEY
    echo.
    pause
)

REM Launch Streamlit
echo.
echo Launching BookBrain AI...
echo Open your browser to: http://localhost:8501
echo.
echo Press Ctrl+C to stop the server
echo.

streamlit run app.py

pause
