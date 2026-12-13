@echo off
cd /d "%~dp0"
echo ===== Training only the last split (80-10-10) =====
echo About 1 hour 45 minutes. Results go to splits_log.txt
echo.
python train_splits.py --splits 80-10-10
echo.
pause
