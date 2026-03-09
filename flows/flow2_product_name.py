"""
FLOW 2: 視覚的特徴の抽出 + web_searchによる商品名特定
- 画像からブランド・形状・ロゴ・刻印等の特徴を抽出
- web_searchで商品名候補を検索・照合
- 商品名を確定 or 非特定として処理

TODO: GCP Vision API 切り替え時の対応
  1. pip install google-cloud-vision を追加
  2. .env に GOOGLE_CLOUD_VISION_API_KEY を追加
  3. _web_search_for_product() を vision_api_search() に差し替え
  対象機能：WEB_DETECTION / TEXT_DETECTION / LOGO_DETECTION / LABEL_DETECTION
"""

import json
import logging

import anthropic

logger = logging.getLogger(__name__)

FEATURE_EXTRACTION_PROMPT = """【ステップ1：視覚的特徴の抽出】
商品画像（全枚数）を観察し、以下を抽出してください。

- ブランド名（ロゴ・刻印・タグから読み取れるもの）
- 商品の形状・種別
- カラー
- 素材感
- 金具の色・形状
- 画像内に写っているテキスト・数字・記号（刻印・型番含む）
- その他特徴的な意匠

【ステップ2：web_searchによる商品名特定】
ステップ1の特徴をもとに、web_searchツールを使って商品名を特定してください。

検索クエリの組み立て方：
1. "{ブランド名} {形状} {特徴的な意匠} モデル名 公式"
2. "{ブランド名} {検出テキスト・型番}"（刻印・型番が確認できた場合）
3. "{ブランド名} {カラー} {素材} {形状} 商品名"

【ステップ3：照合・確定】
検索結果の商品スペック・画像と、手元の商品画像を照合してください。
一致する場合は商品名を確定し、一致しない・候補が絞れない場合は非特定として処理してください。

必ず以下のJSON形式のみで返してください（説明文不要）：
{
  "visual_features": {
    "brand": "",
    "shape": "",
    "color": "",
    "material": "",
    "hardware": "",
    "detected_text": "",
    "other": ""
  },
  "search_queries_used": [],
  "candidates": [
    {"name": "", "match_points": [], "mismatch_points": []}
  ],
  "result": {
    "is_identified": true,
    "confirmed_product_name": "",
    "confidence_basis": "",
    "non_identification_reason": ""
  }
}
"""

FEATURE_EXTRACTION_PROMPT_NO_SEARCH = """商品画像（全枚数）を観察し、以下を抽出してください。

- ブランド名（ロゴ・刻印・タグから読み取れるもの）
- 商品の形状・種別
- カラー
- 素材感
- 金具の色・形状
- 画像内に写っているテキスト・数字・記号（刻印・型番含む）
- その他特徴的な意匠

次に、抽出した情報から商品名を推定できる場合は商品名を記載し、
推定できない場合は is_identified を false にしてください。

必ず以下のJSON形式のみで返してください（説明文不要）：
{
  "visual_features": {
    "brand": "",
    "shape": "",
    "color": "",
    "material": "",
    "hardware": "",
    "detected_text": "",
    "other": ""
  },
  "search_queries_used": [],
  "candidates": [],
  "result": {
    "is_identified": false,
    "confirmed_product_name": "",
    "confidence_basis": "",
    "non_identification_reason": "web_search未使用のため視覚情報のみで推定"
  }
}
"""


def _build_image_content(image_data_list: list[dict]) -> list[dict]:
    content = []
    for img in image_data_list:
        content.append({"type": "text", "text": f"【画像 {img['index']}】"})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": img["media_type"],
                "data": img["base64"],
            },
        })
    return content


def _parse_json_response(raw_text: str) -> dict:
    text = raw_text.strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return json.loads(text)


def identify_product(
    client: anthropic.Anthropic,
    image_data_list: list[dict],
    item_id: str,
    use_web_search: bool = True,
) -> dict:
    """
    商品名を特定する

    Args:
        client: Anthropic client
        image_data_list: 全画像データのリスト
        item_id: 商品ID（ログ用）
        use_web_search: web_searchを使用するか

    Returns:
        {
            "visual_features": {...},
            "search_queries_used": [...],
            "candidates": [...],
            "result": {
                "is_identified": bool,
                "confirmed_product_name": str,
                "confidence_basis": str,
                "non_identification_reason": str,
            }
        }
    """
    logger.info(f"[{item_id}] FLOW2: 商品名特定開始 (web_search={use_web_search})")

    content = _build_image_content(image_data_list)

    if use_web_search:
        content.append({"type": "text", "text": FEATURE_EXTRACTION_PROMPT})
        tools = [
            {
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": 5,
            }
        ]
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                tools=tools,
                messages=[{"role": "user", "content": content}],
            )
            # ツール使用後の最終テキストを取得
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text = block.text

            # web_search使用クエリを収集
            search_queries = []
            for block in response.content:
                if hasattr(block, "type") and block.type == "tool_use" and block.name == "web_search":
                    query = block.input.get("query", "")
                    if query:
                        search_queries.append(query)

            result = _parse_json_response(final_text)
            # 実際に使用されたクエリで上書き
            if search_queries:
                result["search_queries_used"] = search_queries

            logger.info(
                f"[{item_id}] FLOW2完了: is_identified={result['result']['is_identified']}, "
                f"name={result['result']['confirmed_product_name']}"
            )
            return result

        except Exception as e:
            logger.warning(f"[{item_id}] FLOW2: web_search失敗 ({e})、フォールバックへ")

    # web_searchなしのフォールバック
    content_no_search = _build_image_content(image_data_list)
    content_no_search.append({"type": "text", "text": FEATURE_EXTRACTION_PROMPT_NO_SEARCH})

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        messages=[{"role": "user", "content": content_no_search}],
    )
    raw_text = response.content[0].text
    result = _parse_json_response(raw_text)

    logger.info(
        f"[{item_id}] FLOW2完了(no-search): is_identified={result['result']['is_identified']}, "
        f"name={result['result']['confirmed_product_name']}"
    )
    return result
