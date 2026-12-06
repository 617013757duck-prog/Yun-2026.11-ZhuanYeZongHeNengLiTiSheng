@echo off
cd /d "%~dp0"
title 银行交易风控助手 - 演示
set "UV=%USERPROFILE%\.cherrystudio\bin\uv.exe"
set "UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple"
set "UV_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple"
set "PYTHONUTF8=1"

echo ==========================================
echo   银行交易风控助手 - 结题演示
echo   首次启动需安装依赖，请等待 1-2 分钟
echo   启动后浏览器访问:
echo     http://localhost:8501
echo   局域网访问: http://本机IP:8501
echo ==========================================
echo.

if not exist "..\线A_模型训练\models\lgbm_fraud_final.txt" goto nomodel
if not exist "..\线A_模型训练\models\lgbm_product_classifier_final.txt" goto nomodel

if exist "%UV%" goto use_uv
python -c "import sys" >nul 2>nul
if %errorlevel%==0 goto use_python
py -c "import sys" >nul 2>nul
if %errorlevel%==0 goto use_py
echo [错误] 未找到 Python 或 uv，请安装 Python 3.10+，然后执行 pip install -r requirements.txt
goto end

:use_uv
"%UV%" run --no-project --with streamlit==1.67.0 --with pandas --with numpy --with lightgbm --with openpyxl streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
goto end

:use_python
python -m streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
goto end

:use_py
py -m streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
goto end

:nomodel
echo [错误] 未找到模型文件，请确认已完整获取仓库中的 线A_模型训练\models 目录。
echo 需要: lgbm_fraud_final.txt / lgbm_product_classifier_final.txt
goto end

:end
echo.
echo 已停止。按任意键关闭窗口。
pause >nul
