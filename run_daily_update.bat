@echo off
rem Runs daily_update.py for the Name That LLM competition (used by Task Scheduler).
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
echo ===== %date% %time% >> daily_update.log
py -3.14 daily_update.py name-that-llm >> daily_update.log 2>&1
