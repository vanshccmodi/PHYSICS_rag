@echo off
echo Setting up Virtual Environment for PHYSICS Project...

python -m venv .venv
call .venv\Scripts\activate

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing Dependencies...
pip install -r requirements.txt

echo Setup Complete!
echo To run the pipeline:
echo    .venv\Scripts\activate
echo    python main_pipeline.py
echo.
echo To run the App:
echo    streamlit run app.py
pause
