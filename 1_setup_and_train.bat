@echo off
cd /d "%~dp0"
echo ===== Step 1: installing libraries =====
python -m pip install torch datasets pillow
echo.
echo ===== Step 2: quick test (300 lines, 2 epochs) =====
python train.py --limit 300 --epochs 2
if errorlevel 1 goto failed
echo.
echo ===== Step 3: full training (this takes a while) =====
python train.py
if errorlevel 1 goto failed
echo.
echo ===== Done! Starting the demo =====
python demo.py
goto end
:failed
echo.
echo Something went wrong - see the message above.
:end
pause
