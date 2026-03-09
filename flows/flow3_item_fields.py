"""
FLOW 3: 記載候補項目の徹底抽出（課題2専用フロー）
20枚の画像を役割分担して解析し、記載候補項目を抽出する
"""

import json
import logging

import anthropic

logger = logging.getLogger(__name__)

ITEM_FIELDS_PROMPT = """あなたはリユース品の専門検品者です。

提供された商品画像を、各画像グループの役割に応じて詳細に観察し、
以下の項目を抽出してください。

各項目は以下の3段階で分類してください：
- "confirmed"（確認できる）
- "unconfirmed"（確認できない）
- "unclear"（写っているが不明瞭）

【全体ショット（overview）から確認する項目】
- ブランド名、商品形状・種別、メインカラー、素材感、全体的なコンディション

【部位クローズアップ（detail）から確認する項目】
- 金具の色・種類、ロゴの形状・位置、刻印内容（文字を正確に転記）、
  型番・シリアルナンバー、製造国表記、サイズ表記

【コンディション箇所（condition）から確認する項目】
- 傷の位置・大きさ・深さ、スレの範囲・程度、汚れの種類・箇所、
  変色・型崩れ・剥がれ等の有無と程度

【付属品・タグ（accessory）から確認する項目】
- 付属品の種類（保存袋・箱・ストラップ・カード等）、
  タグ・ラベルの記載内容（文字を正確に転記）

必ず以下のJSON形式のみで返してください（説明文不要）：
{
  "confirmed": {"項目名": "具体的な内容"},
  "unconfirmed": ["項目名"],
  "unclear": {"項目名": "不明瞭な理由または部分的な情報"}
}
"""


def _build_grouped_content(
    image_data_list: list[dict],
    classification: dict,
) -> list[dict]:
    """分類された画像をグループ表示するコンテンツを構築する"""
    content = []
    groups = {
        "overview": "全体ショット",
        "detail": "部位クローズアップ",
        "condition": "コンディション箇所",
        "accessory": "付属品・タグ",
    }

    # インデックス -> 画像データのマッピング
    idx_to_img = {img["index"]: img for img in image_data_list}

    for group_key, group_label in groups.items():
        indices = classification.get(group_key, [])
        if not indices:
            content.append({"type": "text", "text": f"【{group_label}】画像なし"})
            continue

        content.append({"type": "text", "text": f"【{group_label}】"})
        for idx in indices:
            if idx not in idx_to_img:
                continue
            img = idx_to_img[idx]
            content.append({"type": "text", "text": f"  画像{idx}:"})
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": img["media_type"],
                    "data": img["base64"],
                },
            })

    return content


def extract_item_fields(
    client: anthropic.Anthropic,
    image_data_list: list[dict],
    classification: dict,
    item_id: str,
) -> dict:
    """
    画像から記載候補項目を徹底抽出する

    Args:
        client: Anthropic client
        image_data_list: 全画像データ
        classification: FLOW 1の分類結果
        item_id: 商品ID（ログ用）

    Returns:
        {
            "confirmed": {"項目名": "内容", ...},
            "unconfirmed": ["項目名", ...],
            "unclear": {"項目名": "情報", ...}
        }
    """
    logger.info(f"[{item_id}] FLOW3: 記載候補項目抽出開始")

    content = _build_grouped_content(image_data_list, classification)
    content.append({"type": "text", "text": ITEM_FIELDS_PROMPT})

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=4096,
        messages=[{"role": "user", "content": content}],
    )

    raw_text = response.content[0].text.strip()
    if "```" in raw_text:
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()

    result = json.loads(raw_text)
    for key in ("confirmed", "unconfirmed", "unclear"):
        result.setdefault(key, {} if key != "unconfirmed" else [])

    confirmed_count = len(result["confirmed"])
    unconfirmed_count = len(result["unconfirmed"])
    unclear_count = len(result["unclear"])
    logger.info(
        f"[{item_id}] FLOW3完了: confirmed={confirmed_count}, "
        f"unconfirmed={unconfirmed_count}, unclear={unclear_count}"
    )
    return result
