@echo off
cd /d "%~dp0"
python demo_simple.py
if errorlevel 1 pause
