@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo [holdout] tests\judge_cases_holdout.json  --prompt v3  --repeat 3
echo.
.venv\Scripts\python.exe tests\probe_judge_support.py --cases tests\judge_cases_holdout.json --prompt v3 --repeat 3
echo.
pause
