@echo off
REM Train SwinX2S on Femur dataset

echo ========================================
echo Training SwinX2S on Femur Dataset
echo ========================================

python train.py --config swinx2s_femur

pause
