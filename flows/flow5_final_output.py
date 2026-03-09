"""
FLOW 5: 全9項目 + 社内用アラートの生成
FLOW 1〜4の結果を統合し、既存プロンプトのルールに完全準拠して全項目を出力する
"""

import json
import logging
from pathlib import Path

import anthropic

logger = logging.getLogger(__name__)

BASE_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "base_prompt.txt"

FINAL_OUTPUT_PROMPT_TEMPLATE = """あなたはリユース業界に精通したプロのEC出品担当者です。

以下の事前解析結果をもとに、EC出品用の全項目を出力してください。

【事前解析結果サマリー】
- 確定商品名：{confirmed_product_name}
- 特定根拠：{confidence_basis}
- 確認済み記載項目：
{confirmed_fields}
- 補完可能項目（標準スペックより）：
{supplementable_fields}
- 記載不可項目：{unwritable_fields}
- コンディション観察結果：
{condition_observations}
- ブランド・視覚的特徴：
{visual_features}

【ベースプロンプト（出力ルール）】
{base_prompt}

---
上記ルールに完全に従い、以下のJSON形式で全項目と社内用アラートを出力してください。
（説明文は不要です。JSONのみ返してください）

{{
  "title_common": "",
  "title_yahoo_auction": "",
  "title_buyma": "",
  "catchcopy_rakuten": "",
  "catchcopy_yahoo_shopping": "",
  "description": "",
  "condition_detail": "",
  "condition_rank": "",
  "other_info": "",
  "internal_alert": "",
  "origin_country": "",
  "material": "",
  "display_color": "",
  "color_search": "",
  "model_number": ""
}}

フィールド説明：
- title_common: 商品タイトル①（共通・スニダン用, 127文字以内）
- title_yahoo_auction: 商品タイトル②（ヤフオク用, 65文字以内）
- title_buyma: 商品タイトル③（BUYMA用, 30文字以内）
- catchcopy_rakuten: キャッチコピー①（楽天用）
- catchcopy_yahoo_shopping: キャッチコピー②（ヤフーショッピング用）
- description: 商品説明（HTML不使用）
- condition_detail: コンディション詳細
- condition_rank: コンディションランク（S/A/B/C/D）
- other_info: その他情報
- internal_alert: 社内用アラート（総評・真贋アラート）※CSVには含めない
- origin_country: 原産国（不明な場合は空文字）
- material: 素材（不明な場合は空文字）
- display_color: 表記カラー（不明な場合は空文字）
- color_search: カラー検索用キーワード（不明な場合は空文字）
- model_number: 型番（不明な場合は空文字）
"""


def _load_base_prompt() -> str:
    if BASE_PROMPT_PATH.exists():
        return BASE_PROMPT_PATH.read_text(encoding="utf-8")
    return "（ベースプロンプトが見つかりません。標準的なリユース出品ルールに従ってください）"


def _format_dict(d: dict, indent: int = 2) -> str:
    if not d:
        return "  （なし）"
    return "\n".join(f"{' ' * indent}- {k}: {v}" for k, v in d.items())


def _format_list(lst: list) -> str:
    if not lst:
        return "（なし）"
    return "、".join(lst)


def generate_final_output(
    client: anthropic.Anthropic,
    image_data_list: list[dict],
    flow2_result: dict,
    flow3_result: dict,
    flow4_result: dict,
    item_id: str,
) -> dict:
    """
    全9項目と社内用アラートを生成する

    Args:
        client: Anthropic client
        image_data_list: 全画像データ（最終確認用に提供）
        flow2_result: FLOW 2の結果
        flow3_result: FLOW 3の結果
        flow4_result: FLOW 4の結果
        item_id: 商品ID（ログ用）

    Returns:
        出力フィールドの辞書
    """
    logger.info(f"[{item_id}] FLOW5: 最終出力生成開始")

    product_result = flow2_result.get("result", {})
    confirmed_product_name = product_result.get("confirmed_product_name", "") or "非特定"
    confidence_basis = product_result.get("confidence_basis", "") or "特定不可"
    visual_features = flow2_result.get("visual_features", {})

    # FLOW3の確認済み + FLOW4の補完可能をマージ（FLOW3優先）
    confirmed_all = {}
    confirmed_all.update(flow4_result.get("confirmed", {}))
    confirmed_all.update(flow3_result.get("confirmed", {}))  # FLOW3で上書き

    supplementable = flow4_result.get("supplementable", {})
    unwritable = flow3_result.get("unconfirmed", []) + flow4_result.get("unwritable", [])

    # コンディション情報をFLOW3のunclearも含めて整理
    condition_confirmed = {
        k: v for k, v in confirmed_all.items()
        if any(word in k for word in ["傷", "スレ", "汚れ", "変色", "型崩れ", "コンディション"])
    }
    condition_unclear = flow3_result.get("unclear", {})

    condition_obs_parts = []
    if condition_confirmed:
        condition_obs_parts.append("【確認済み】\n" + _format_dict(condition_confirmed))
    if condition_unclear:
        condition_obs_parts.append("【不明瞭】\n" + _format_dict(condition_unclear))
    condition_observations = "\n".join(condition_obs_parts) or "  特筆すべきダメージなし"

    base_prompt = _load_base_prompt()

    prompt = FINAL_OUTPUT_PROMPT_TEMPLATE.format(
        confirmed_product_name=confirmed_product_name,
        confidence_basis=confidence_basis,
        confirmed_fields=_format_dict(confirmed_all),
        supplementable_fields=_format_dict(supplementable),
        unwritable_fields=_format_list(list(set(unwritable))),
        condition_observations=condition_observations,
        visual_features=_format_dict(visual_features),
        base_prompt=base_prompt,
    )

    # 全画像をコンテキストとして渡す（最大10枚に制限してトークン節約）
    content = []
    for img in image_data_list[:10]:
        content.append({"type": "text", "text": f"【参照画像 {img['index']}】"})
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": img["media_type"],
                "data": img["base64"],
            },
        })
    content.append({"type": "text", "text": prompt})

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=8192,
        messages=[{"role": "user", "content": content}],
    )

    raw_text = response.content[0].text.strip()
    if "```" in raw_text:
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()

    result = json.loads(raw_text)

    # 必須フィールドのデフォルト保証
    defaults = {
        "title_common": "",
        "title_yahoo_auction": "",
        "title_buyma": "",
        "catchcopy_rakuten": "",
        "catchcopy_yahoo_shopping": "",
        "description": "",
        "condition_detail": "",
        "condition_rank": "C",
        "other_info": "",
        "internal_alert": "",
        "origin_country": "",
        "material": "",
        "display_color": "",
        "color_search": "",
        "model_number": "",
    }
    for k, v in defaults.items():
        result.setdefault(k, v)

    logger.info(
        f"[{item_id}] FLOW5完了: title={result['title_common'][:30]}..., "
        f"rank={result['condition_rank']}"
    )
    return result
