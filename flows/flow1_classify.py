"""
FLOW 1: 画像役割分類
20枚の商品画像を「全体 / 部位 / コンディション / 付属品・タグ」に自動分類する
"""

import json
import logging
from pathlib import Path

import anthropic

logger = logging.getLogger(__name__)

CLASSIFICATION_PROMPT = """以下の商品画像を観察し、各画像を下記の役割に分類してください。

役割カテゴリ：
- "overview"：商品全体が写っている（正面・背面・側面）
- "detail"：金具・ロゴ・刻印・ファスナー・縫製等のクローズアップ
- "condition"：傷・スレ・汚れ・変色等のコンディション箇所
- "accessory"：付属品・内装・タグ・ラベル・シリアルナンバー

出力形式（JSON）：
{
  "overview": [画像インデックスのリスト（0始まり）],
  "detail": [画像インデックスのリスト],
  "condition": [画像インデックスのリスト],
  "accessory": [画像インデックスのリスト]
}

※1枚の画像が複数の役割を持つ場合は複数カテゴリに含めてください
※必ずJSONのみを返し、説明文は不要です
"""


def classify_images(
    client: anthropic.Anthropic,
    image_data_list: list[dict],
    item_id: str,
) -> dict:
    """
    画像をロールごとに分類する

    Args:
        client: Anthropic client
        image_data_list: [{"index": int, "base64": str, "media_type": str}, ...]
        item_id: 商品ID（ログ用）

    Returns:
        {"overview": [...], "detail": [...], "condition": [...], "accessory": [...]}
    """
    if len(image_data_list) <= 1:
        logger.info(f"[{item_id}] FLOW1: 画像が1枚のためスキップ - 全カテゴリに index=0 を割り当て")
        return {
            "overview": [0],
            "detail": [0],
            "condition": [0],
            "accessory": [0],
        }

    logger.info(f"[{item_id}] FLOW1: {len(image_data_list)}枚の画像を分類開始")

    content = []
    for img in image_data_list:
        content.append({
            "type": "text",
            "text": f"【画像 {img['index']}】",
        })
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": img["media_type"],
                "data": img["base64"],
            },
        })
    content.append({"type": "text", "text": CLASSIFICATION_PROMPT})

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{"role": "user", "content": content}],
    )

    raw_text = response.content[0].text.strip()
    logger.debug(f"[{item_id}] FLOW1 response: {raw_text}")

    # JSON抽出（コードブロックが含まれる場合を考慮）
    if "```" in raw_text:
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()

    result = json.loads(raw_text)

    # デフォルトキーを保証
    for key in ("overview", "detail", "condition", "accessory"):
        result.setdefault(key, [])

    logger.info(
        f"[{item_id}] FLOW1完了: overview={result['overview']}, "
        f"detail={result['detail']}, condition={result['condition']}, "
        f"accessory={result['accessory']}"
    )
    return result
