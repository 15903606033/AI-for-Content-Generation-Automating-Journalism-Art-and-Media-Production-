@echo off
chcp 65001 >nul
cd /d "%~dp0.."
if not exist logs mkdir logs
set LOG=logs\00_env_check.txt
echo === DATE === > %LOG%
date /t >> %LOG%
time /t >> %LOG%
echo === nvidia-smi === >> %LOG%
nvidia-smi >> %LOG% 2>&1
echo === where python === >> %LOG%
where python >> %LOG% 2>&1
where py >> %LOG% 2>&1
where conda >> %LOG% 2>&1
where ffmpeg >> %LOG% 2>&1
echo === python version === >> %LOG%
python --version >> %LOG% 2>&1
py -0p >> %LOG% 2>&1
echo === torch === >> %LOG%
python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.version.cuda);print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'nogpu');print(torch.cuda.get_device_properties(0).total_memory/1e9 if torch.cuda.is_available() else 0)" >> %LOG% 2>&1
echo === packages === >> %LOG%
python -m pip list >> %LOG% 2>&1
echo === disk === >> %LOG%
wmic logicaldisk get caption,freespace,size >> %LOG% 2>&1
echo === cpu/ram === >> %LOG%
wmic cpu get name,numberofcores >> %LOG% 2>&1
wmic computersystem get totalphysicalmemory >> %LOG% 2>&1
echo === net === >> %LOG%
python -c "import urllib.request;print(urllib.request.urlopen('https://huggingface.co',timeout=15).status)" >> %LOG% 2>&1
echo DONE >> %LOG%
