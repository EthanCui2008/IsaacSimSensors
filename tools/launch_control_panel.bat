@echo off
setlocal
set "SCRIPT=%~dp0runpod_control_panel.py"
if exist "%USERPROFILE%\miniforge3\python.exe" (
    "%USERPROFILE%\miniforge3\python.exe" "%SCRIPT%"
    goto :eof
)
if exist "%USERPROFILE%\anaconda3\python.exe" (
    "%USERPROFILE%\anaconda3\python.exe" "%SCRIPT%"
    goto :eof
)
where py >nul 2>nul && (
    py -3 "%SCRIPT%"
    goto :eof
)
python "%SCRIPT%"
