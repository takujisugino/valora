@echo off
REM EC出品AI - 起動スクリプト（Windows用）
REM このファイルをダブルクリックで起動できます

cd /d "%~dp0"

REM 仮想環境がなければ作成
if not exist ".venv" (
    echo 初回セットアップ中...
    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
)

echo アプリを起動しています...
echo ブラウザが開かない場合は http://localhost:8501 にアクセスしてください
.venv\Scripts\streamlit run app.py
pause
