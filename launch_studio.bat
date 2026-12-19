@echo off
if exist "C:\Users\zhiyu\miniconda3\pythonw.exe" (
    start "" "C:\Users\zhiyu\miniconda3\pythonw.exe" "%~dp0cursor_studio.pyw"
) else (
    start "" pythonw "%~dp0cursor_studio.pyw"
)
