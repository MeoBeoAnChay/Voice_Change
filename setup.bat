@echo off
cd /d "%~dp0"
echo [1/4] Tao moi truong ao venv (Python 3.10)...
python -m venv venv

echo [2/4] Cai PyTorch CUDA 12.1...
.\venv\Scripts\pip.exe install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121

echo [3/4] Cai cac thu vien trong requirements.txt...
.\venv\Scripts\pip.exe install -r requirements.txt

echo [4/4] Cai fairseq 0.12.2 (che do pure-Python)...
set READTHEDOCS=True
.\venv\Scripts\pip.exe install --no-deps fairseq==0.12.2

echo Hoan tat! Hay chep file .pth/.index vao models\ va chay run_app.bat.
pause
