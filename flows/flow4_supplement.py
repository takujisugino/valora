"""
FLOW 4: 標準スペック補完（課題2専用フロー）
確定した商品名からweb_searchで標準スペックを取得し、
画像確認済み項目と照合して「確認済み / 補完可能 / 記載不可」に分類する
"""

import json
import logging

import anthropic

logger = logging.getLogger(__name__)

SUPPLEMENT_PROMPT_TEMPLATE = """【確定した商品名】{product_name}
【画像から確認できた項目】
{confirmed_fields}

ステップ1：web_searchで"{product_name} 公式スペック 素材 サイズ 詳細"を検索し、
           この商品の標準スペックを取得してください。

ステップ2：以下の3つに分類してください。
- "confirmed"：画像で確認できており、標準スペックとも一致する項目
- "supplementable"：画像からは確認できないが、標準仕様として記載可能な項目
- "unwritable"：画像からも確認できず、標準仕様としても断定できない項目

必ず以下のJSON形式のみで返してください（説明文不要）：
{{
  "standard_specs": {{"項目名": "内容"}},
  "confirmed": {{"項目名": "内容"}},
  "supplementable": {{"項目名": "内容（標準仕様）"}},
  "unwritable": ["項目名"]
}}
"""

SUPPLEMENT_PROMPT_NO_PRODUCT = """商品名が特定できなかったため、標準スペック補完はスキップします。

必ず以下のJSON形式のみで返してください：
{
  "standard_specs": {},
  "confirmed": {},
  "supplementable": {},
  "unwritable": []
}
"""


def supplement_specs(
    client: anthropic.Anthropic,
    flow2_result: dict,
    flow3_result: dict,
    item_id: str,
    use_web_search: bool = True,
) -> dict:
    """
    標準スペック補完を実行する

    Args:
        client: Anthropic client
        flow2_result: FLOW 2の結果（商品名特定）
        flow3_result: FLOW 3の結果（記載候補項目）
        item_id: 商品ID（ログ用）
        use_web_search: web_searchを使用するか

    Returns:
        {
            "standard_specs": {...},
            "confirmed": {...},
            "supplementable": {...},
            "unwritable": [...]
        }
    """
    product_result = flow2_result.get("result", {})
    is_identified = product_result.get("is_identified", False)
    product_name = product_result.get("confirmed_product_name", "")

    if not is_identified or not product_name:
        logger.info(f"[{item_id}] FLOW4: 商品名未特定のためスキップ")
        return {
            "standard_specs": {},
            "confirmed": {},
            "supplementable": {},
            "unwritable": [],
        }

    logger.info(f"[{item_id}] FLOW4: 標準スペック補完開始 (商品名: {product_name})")

    confirmed_fields = flow3_result.get("confirmed", {})
    confirmed_text = "\n".join(f"  - {k}: {v}" for k, v in confirmed_fields.items())

    prompt = SUPPLEMENT_PROMPT_TEMPLATE.format(
        product_name=product_name,
        confirmed_fields=confirmed_text or "  （なし）",
    )

    if use_web_search:
        tools = [
            {
                "type": "web_search_20250305",
                "name": "web_search",
                "max_uses": 3,
            }
        ]
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=2048,
                tools=tools,
                messages=[{"role": "user", "content": prompt}],
            )
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text = block.text

            result = _parse_json(final_text)
            logger.info(
                f"[{item_id}] FLOW4完了: "
                f"supplementable={list(result.get('supplementable', {}).keys())}"
            )
            return result

        except Exception as e:
            logger.warning(f"[{item_id}] FLOW4: web_search失敗 ({e})、フォールバックへ")

    # web_searchなしのフォールバック
    fallback_prompt = (
        f"商品名「{product_name}」の一般的なスペックを知っている範囲で記載してください。\n"
        f"知らない場合は supplementable と unwritable を空にしてください。\n\n"
        + SUPPLEMENT_PROMPT_TEMPLATE.replace(
            "ステップ1：web_searchで\"{product_name} 公式スペック 素材 サイズ 詳細\"を検索し、\n"
            "           この商品の標準スペックを取得してください。\n\n", ""
        ).format(product_name=product_name, confirmed_fields=confirmed_text or "  （なし）")
    )

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2048,
        messages=[{"role": "user", "content": fallback_prompt}],
    )
    result = _parse_json(response.content[0].text)
    logger.info(f"[{item_id}] FLOW4完了(no-search)")
    return result


def _parse_json(raw_text: str) -> dict:
    text = raw_text.strip()
    if "```" in text:
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    result = json.loads(text)
    for key in ("standard_specs", "confirmed", "supplementable"):
        result.setdefault(key, {})
    result.setdefault("unwritable", [])
    return result
