@echo off
REM Train TransVert on Hip dataset

echo ========================================
echo Training TransVert on Hip Dataset
echo ========================================

python train.py --config transvert_hip --epochs 30

pause
