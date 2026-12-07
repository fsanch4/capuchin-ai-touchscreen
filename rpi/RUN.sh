#!/bin/bash
cd ~/capuchin-ai-touchscreen/rpi
source ~/miniconda3/etc/profile.d/conda.sh
conda activate capuchinai
PYTHONWARNINGS=ignore::FutureWarning python run_capuchinai.py
