# EC出品AIワークフロー

商品画像（1商品あたり最大20枚）を入力として、リユース品EC出品に必要な全9項目のテキストを生成し、**ワサビスイッチへのCSVアップロード用ファイル**として出力します。

## 出力項目

| 項目 | 説明 |
|------|------|
| 商品タイトル① | 共通・スニダン用（127文字以内） |
| 商品タイトル② | ヤフオク用（65文字以内） |
| 商品タイトル③ | BUYMA用（30文字以内） |
| キャッチコピー① | 楽天用 |
| キャッチコピー② | ヤフーショッピング用 |
| 商品説明 | 詳細説明テキスト |
| コンディション詳細 | 傷・スレ・汚れ等の詳細 |
| コンディションランク | S / A / B / C / D |
| その他情報 | 補足情報 |
| 社内用アラート | 総評・真贋アラート（CSVには含まれない） |

## ワークフロー概要

```
FLOW 1  画像の役割分類
        └─ 全体 / 部位クローズアップ / コンディション / 付属品・タグ

FLOW 2  視覚的特徴の抽出 + web_searchによる商品名特定
        └─ ブランド・形状・ロゴ・刻印等を抽出 → 商品名を確定 or 非特定

FLOW 3  記載候補項目の徹底抽出
        └─ 画像グループごとに専用プロンプトで解析

FLOW 4  標準スペック補完
        └─ 確定商品名からweb_searchでスペックを取得・照合

FLOW 5  全9項目 + 社内用アラートの生成
        └─ FLOW 1〜4の結果を統合して出力
```

## セットアップ

```bash
# 1. 依存ライブラリのインストール
pip install -r requirements.txt

# 2. 環境変数の設定
cp .env.example .env
# .env を編集して ANTHROPIC_API_KEY を設定
```

## 使い方

```bash
# 単一商品
python main.py --images ./images/item001/

# 複数商品を一括処理
python main.py --batch ./images/

# 出力先を指定
python main.py --batch ./images/ --output ./my_output/

# web_searchを使用しない（オフライン）
python main.py --images ./images/item001/ --no-web-search
```

## 出力ファイル

```
output/
├── wasabi_output_{timestamp}.csv   # ワサビスイッチ用CSVファイル
├── result.json                     # 処理サマリー
├── {item_id}_result.json           # 商品ごとの全フロー結果
└── logs/
    ├── workflow_{timestamp}.log    # 実行ログ
    ├── {item_id}_flow1.json        # FLOW1の出力
    ├── {item_id}_flow2.json        # FLOW2の出力
    ├── {item_id}_flow3.json        # FLOW3の出力
    ├── {item_id}_flow4.json        # FLOW4の出力
    └── {item_id}_flow5.json        # FLOW5の出力
```

## 画像フォルダ構成

```
images/
├── item001/
│   ├── 01_front.jpg
│   ├── 02_back.jpg
│   └── ...（最大20枚）
└── item002/
    └── ...
```

## ワサビスイッチCSVテンプレートの差し替え方法

`main.py` の `WASABI_CSV_COLUMNS` と `FIELD_TO_WASABI_COL` を実際のテンプレートの列名に合わせて編集してください。

```python
# main.py 内
WASABI_CSV_COLUMNS = [
    "実際の列名①",   # ← ワサビスイッチのテンプレートの列名に差し替え
    "実際の列名②",
    ...
]

FIELD_TO_WASABI_COL = {
    "title_common": "実際の列名①",  # ← 同様に差し替え
    ...
}
```

## GCP Vision API への切り替え（将来対応）

GCPアカウント取得後は `flows/flow2_product_name.py` のコメントを参照してください。

```bash
# 追加インストール
pip install google-cloud-vision

# .env に追加
GOOGLE_CLOUD_VISION_API_KEY=your_key_here
```

## 必要な環境

- Python 3.11以上
- Anthropic API Key（Claude claude-sonnet-4-20250514 モデルへのアクセス）
