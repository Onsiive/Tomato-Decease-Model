@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto ready
py -3.12 -c "import sys" >nul 2>&1
if errorlevel 1 goto fallback
py -3.12 -m venv .venv
if errorlevel 1 goto fail
goto ready
:fallback
python -c "import sys; assert sys.version_info[:2] == (3,12)" >nul 2>&1
if errorlevel 1 goto python
python -m venv .venv
if errorlevel 1 goto fail
:ready
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip --version >nul 2>&1
if errorlevel 1 "%PY%" -m ensurepip --upgrade
if not exist ".venv\siap.txt" goto install
fc /b environment\requirements.txt ".venv\siap.txt" >nul 2>&1
if not errorlevel 1 goto run
:install
echo Memasang pustaka. Instalasi pertama memerlukan internet.
"%PY%" -m pip install -r environment\requirements.txt
if errorlevel 1 goto fail
copy /y environment\requirements.txt ".venv\siap.txt" >nul
:run
pushd code
"..\%PY%" -m streamlit run app.py
popd
if errorlevel 1 goto fail
exit /b 0
:python
echo Pasang Python 3.12 64-bit lalu buka kembali file ini.
pause
exit /b 1
:fail
echo Jalankan dari folder yang sudah diekstrak dan periksa pesan di atas.
pause
exit /b 1
