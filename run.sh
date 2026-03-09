#!/bin/bash
# EC出品AI - 起動スクリプト（Mac / Linux用）
# このファイルをダブルクリック（または右クリック→開く）で起動できます

cd "$(dirname "$0")"

# 仮想環境がなければ作成
if [ ! -d ".venv" ]; then
    echo "初回セットアップ中..."
    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
fi

echo "アプリを起動しています..."
echo "ブラウザが開かない場合は http://localhost:8501 にアクセスしてください"
.venv/bin/streamlit run app.py
