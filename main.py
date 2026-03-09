"""
EC出品用AIワークフロー
商品画像から全9項目のテキストを生成し、ワサビスイッチCSVとして出力する

使い方：
  # 単一商品
  python main.py --images ./images/item001/

  # 複数商品を一括処理
  python main.py --batch ./images/
"""

import argparse
import base64
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic
import pandas as pd
from dotenv import load_dotenv

from flows.flow1_classify import classify_images
from flows.flow2_product_name import identify_product
from flows.flow3_item_fields import extract_item_fields
from flows.flow4_supplement import supplement_specs
from flows.flow5_final_output import generate_final_output

load_dotenv()

# ──────────────────────────────────────────────
# ワサビスイッチ CSV列定義
# ⚠️ テンプレート入手後に実際の列名に差し替えてください
# ──────────────────────────────────────────────
WASABI_CSV_COLUMNS = [
    "商品タイトル①",           # ← ワサビスイッチの実際の列名に差し替え
    "商品タイトル②",
    "商品タイトル③",
    "キャッチコピー①",
    "キャッチコピー②",
    "商品説明",
    "コンディション詳細",
    "コンディションランク",
    "その他情報",
    "原産国",
    "素材",
    "表記カラー",
    "カラー検索",
    "型番",
    "画像ファイル",             # パターンA: カンマ区切りファイル名 or パターンB: フォルダパス
]

# Flow5の出力フィールド → ワサビスイッチCSV列名のマッピング
FIELD_TO_WASABI_COL = {
    "title_common":             "商品タイトル①",
    "title_yahoo_auction":      "商品タイトル②",
    "title_buyma":              "商品タイトル③",
    "catchcopy_rakuten":        "キャッチコピー①",
    "catchcopy_yahoo_shopping": "キャッチコピー②",
    "description":              "商品説明",
    "condition_detail":         "コンディション詳細",
    "condition_rank":           "コンディションランク",
    "other_info":               "その他情報",
    "origin_country":           "原産国",
    "material":                 "素材",
    "display_color":            "表記カラー",
    "color_search":             "カラー検索",
    "model_number":             "型番",
}

MAX_IMAGES = 20
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_API_RETRIES = 3


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"workflow_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def load_images(image_dir: Path) -> list[dict]:
    """
    指定フォルダから画像を読み込み、base64エンコードして返す
    最大MAX_IMAGES枚まで処理する
    """
    files = sorted(
        f for f in image_dir.iterdir()
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    )[:MAX_IMAGES]

    if not files:
        raise ValueError(f"画像ファイルが見つかりません: {image_dir}")

    image_data_list = []
    for idx, f in enumerate(files):
        raw = f.read_bytes()
        b64 = base64.standard_b64encode(raw).decode("utf-8")
        ext = f.suffix.lower()
        media_type_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }
        image_data_list.append({
            "index": idx,
            "filename": f.name,
            "base64": b64,
            "media_type": media_type_map.get(ext, "image/jpeg"),
        })

    return image_data_list


def _image_col_value(image_dir: Path, image_data_list: list[dict]) -> str:
    """
    画像列の値を生成する
    パターンA: カンマ区切りファイル名
    パターンB: フォルダパス（コメントアウトで切り替え可能）
    """
    # パターンA：カンマ区切りファイル名
    return ",".join(img["filename"] for img in image_data_list)

    # パターンB：フォルダパス（↑をコメントアウトしてこちらを有効化）
    # return str(image_dir)


def process_item(
    client: anthropic.Anthropic,
    image_dir: Path,
    output_dir: Path,
    use_web_search: bool = True,
) -> dict | None:
    """
    1商品分のワークフローを実行する

    Returns:
        CSVに書き込む行データの辞書、またはエラー時None
    """
    item_id = image_dir.name
    logger = logging.getLogger(__name__)
    logger.info(f"=== 商品処理開始: {item_id} ===")

    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # 画像読み込み
    try:
        image_data_list = load_images(image_dir)
    except ValueError as e:
        logger.error(f"[{item_id}] 画像読み込みエラー: {e}")
        return None

    logger.info(f"[{item_id}] {len(image_data_list)}枚の画像を読み込みました")

    flow_results = {}

    # ── FLOW 1: 画像分類 ──────────────────────────
    flow1_result = _retry(
        lambda: classify_images(client, image_data_list, item_id),
        item_id=item_id,
        flow_name="FLOW1",
    )
    if flow1_result is None:
        return None
    flow_results["flow1"] = flow1_result

    # ── FLOW 2: 商品名特定 ─────────────────────────
    flow2_result = _retry(
        lambda: identify_product(client, image_data_list, item_id, use_web_search),
        item_id=item_id,
        flow_name="FLOW2",
    )
    if flow2_result is None:
        return None
    flow_results["flow2"] = flow2_result

    # ── FLOW 3: 記載候補項目抽出 ──────────────────
    flow3_result = _retry(
        lambda: extract_item_fields(client, image_data_list, flow1_result, item_id),
        item_id=item_id,
        flow_name="FLOW3",
    )
    if flow3_result is None:
        return None
    flow_results["flow3"] = flow3_result

    # ── FLOW 4: 標準スペック補完 ──────────────────
    flow4_result = _retry(
        lambda: supplement_specs(client, flow2_result, flow3_result, item_id, use_web_search),
        item_id=item_id,
        flow_name="FLOW4",
    )
    if flow4_result is None:
        return None
    flow_results["flow4"] = flow4_result

    # ── FLOW 5: 最終出力生成 ──────────────────────
    flow5_result = _retry(
        lambda: generate_final_output(
            client, image_data_list,
            flow2_result, flow3_result, flow4_result,
            item_id,
        ),
        item_id=item_id,
        flow_name="FLOW5",
    )
    if flow5_result is None:
        return None
    flow_results["flow5"] = flow5_result

    # フロー結果をJSONとして保存
    result_json = {
        "item_id": item_id,
        "image_dir": str(image_dir),
        "processed_at": datetime.now().isoformat(),
        "flows": flow_results,
    }
    json_path = output_dir / f"{item_id}_result.json"
    json_path.write_text(
        json.dumps(result_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(f"[{item_id}] result.json を保存: {json_path}")

    # フロー別ログ保存
    for flow_name, flow_data in flow_results.items():
        log_path = logs_dir / f"{item_id}_{flow_name}.json"
        log_path.write_text(
            json.dumps(flow_data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # CSV行データを構築
    row = {}
    for field, col in FIELD_TO_WASABI_COL.items():
        row[col] = flow5_result.get(field, "")

    row["画像ファイル"] = _image_col_value(image_dir, image_data_list)
    row["__item_id__"] = item_id  # CSVには含めない（後で除去）

    logger.info(f"=== 商品処理完了: {item_id} ===")
    return row


def _retry(func, item_id: str, flow_name: str, max_retries: int = MAX_API_RETRIES):
    """指数バックオフでリトライする"""
    logger = logging.getLogger(__name__)
    for attempt in range(1, max_retries + 1):
        try:
            return func()
        except Exception as e:
            if attempt == max_retries:
                logger.error(
                    f"[{item_id}] {flow_name}: {max_retries}回試行後も失敗: {e}"
                )
                return None
            wait = 2 ** attempt
            logger.warning(
                f"[{item_id}] {flow_name}: エラー ({e})、{wait}秒後にリトライ "
                f"({attempt}/{max_retries})"
            )
            time.sleep(wait)


def find_item_dirs(batch_dir: Path) -> list[Path]:
    """バッチディレクトリから商品フォルダを列挙する"""
    dirs = [
        d for d in sorted(batch_dir.iterdir())
        if d.is_dir() and any(
            f.suffix.lower() in SUPPORTED_EXTENSIONS for f in d.iterdir()
            if f.is_file()
        )
    ]
    return dirs


def save_csv(rows: list[dict], output_path: Path) -> None:
    """ワサビスイッチ用CSVを保存する"""
    # __item_id__ 列を除去
    clean_rows = [{k: v for k, v in row.items() if k != "__item_id__"} for row in rows]
    df = pd.DataFrame(clean_rows, columns=WASABI_CSV_COLUMNS)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")  # BOM付きでExcelでも開ける
    logging.getLogger(__name__).info(f"CSVを保存: {output_path} ({len(df)}行)")


def main():
    parser = argparse.ArgumentParser(
        description="EC出品用AIワークフロー: 商品画像からワサビスイッチ用CSVを生成します"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--images",
        type=Path,
        metavar="IMAGE_DIR",
        help="単一商品の画像フォルダパス（例: ./images/item001/）",
    )
    group.add_argument(
        "--batch",
        type=Path,
        metavar="BATCH_DIR",
        help="複数商品を一括処理するフォルダパス（例: ./images/）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./output"),
        metavar="OUTPUT_DIR",
        help="出力フォルダパス（デフォルト: ./output）",
    )
    parser.add_argument(
        "--no-web-search",
        action="store_true",
        help="web_searchを使用しない（オフライン動作）",
    )
    args = parser.parse_args()

    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(output_dir / "logs")

    logger = logging.getLogger(__name__)
    logger.info("EC出品AIワークフロー 起動")

    client = anthropic.Anthropic()
    use_web_search = not args.no_web_search

    # 処理対象の商品フォルダを収集
    if args.images:
        item_dirs = [args.images]
    else:
        item_dirs = find_item_dirs(args.batch)
        if not item_dirs:
            logger.error(f"商品フォルダが見つかりません: {args.batch}")
            sys.exit(1)
        logger.info(f"{len(item_dirs)}商品を処理します")

    # 各商品を処理
    rows = []
    failed_items = []

    for item_dir in item_dirs:
        row = process_item(client, item_dir, output_dir, use_web_search)
        if row is not None:
            rows.append(row)
        else:
            failed_items.append(item_dir.name)

    # まとめてCSV保存
    if rows:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = output_dir / f"wasabi_output_{timestamp}.csv"
        save_csv(rows, csv_path)
        print(f"\n✓ CSV出力完了: {csv_path}")
        print(f"  成功: {len(rows)}商品")
    else:
        logger.warning("出力できた商品がありませんでした")

    if failed_items:
        print(f"\n✗ 失敗した商品 ({len(failed_items)}件): {', '.join(failed_items)}")
        print("  詳細は output/logs/ のログファイルを確認してください")

    # 統合 result.json を保存
    summary = {
        "processed_at": datetime.now().isoformat(),
        "total": len(item_dirs),
        "success": len(rows),
        "failed": failed_items,
        "output_csv": str(csv_path) if rows else None,
    }
    summary_path = output_dir / "result.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(f"サマリーを保存: {summary_path}")


if __name__ == "__main__":
    main()
