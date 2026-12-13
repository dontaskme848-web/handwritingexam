@echo off
cd /d "%~dp0"
echo ===== Training on 3 different splits (50-25-25, 70-15-15, 80-10-10) =====
echo This takes a few hours on the CPU. Results go to splits_results.txt
echo.
python train_splits.py
echo.
pause
