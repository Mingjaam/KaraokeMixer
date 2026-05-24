@echo off
cd /d "%~dp0"
pip install customtkinter sounddevice pyaudiowpatch numpy
python karaoke_mixer.py
pause
