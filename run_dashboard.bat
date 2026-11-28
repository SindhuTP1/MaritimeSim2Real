@echo off
REM Double-click to open the MaritimeSim2Real dashboard in your browser.
cd /d "%~dp0"
if exist .venv\Scripts\activate.bat call .venv\Scripts\activate.bat
python -m streamlit run dashboard.py
pause
