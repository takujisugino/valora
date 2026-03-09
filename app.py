"""
EC出品AIワークフロー - Webアプリ（Streamlit）
ブラウザから画像をアップロードするだけでワサビスイッチ用CSVを生成できます
"""

import base64
import io
import json
import logging
import os
import time
import zipfile
from datetime import datetime
from pathlib import Path

import anthropic
import pandas as pd
import streamlit as st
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
    "商品タイトル①",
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
    "画像ファイル",
]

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

MAX_IMAGES_PER_ITEM = 20
SUPPORTED_TYPES = ["jpg", "jpeg", "png", "webp"]
MEDIA_TYPE_MAP = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "webp": "image/webp",
}

logging.basicConfig(level=logging.INFO)


# ────────────────────────────────────────────────────────────
# ページ設定
# ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EC出品AI",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🏷️ EC出品AI — ワサビスイッチ用CSV生成")
st.caption("商品画像をアップロードするだけで、出品用テキストを自動生成してCSVに書き出します")


# ────────────────────────────────────────────────────────────
# サイドバー：設定
# ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 設定")

    api_key_input = st.text_input(
        "Anthropic API Key",
        value=os.environ.get("ANTHROPIC_API_KEY", ""),
        type="password",
        help=".envファイルに ANTHROPIC_API_KEY=xxx を設定しておくと自動入力されます",
    )

    use_web_search = st.toggle(
        "web検索で商品名を特定する",
        value=True,
        help="ONにすると精度が上がりますが処理時間が長くなります",
    )

    st.divider()
    st.markdown("""
**使い方**
1. APIキーを入力
2. 商品名を入力（任意）
3. 商品画像をアップロード
4. 「生成開始」ボタンを押す
5. CSVをダウンロード

**対応形式**：JPG / PNG / WEBP
**最大枚数**：1商品あたり20枚
""")


# ────────────────────────────────────────────────────────────
# ヘルパー関数
# ────────────────────────────────────────────────────────────
def files_to_image_data(uploaded_files: list) -> list[dict]:
    image_data_list = []
    for idx, uf in enumerate(uploaded_files[:MAX_IMAGES_PER_ITEM]):
        ext = uf.name.rsplit(".", 1)[-1].lower()
        raw = uf.read()
        b64 = base64.standard_b64encode(raw).decode("utf-8")
        image_data_list.append({
            "index": idx,
            "filename": uf.name,
            "base64": b64,
            "media_type": MEDIA_TYPE_MAP.get(ext, "image/jpeg"),
        })
    return image_data_list


def build_csv_row(flow5_result: dict, image_data_list: list[dict]) -> dict:
    row = {}
    for field, col in FIELD_TO_WASABI_COL.items():
        row[col] = flow5_result.get(field, "")
    row["画像ファイル"] = ",".join(img["filename"] for img in image_data_list)
    return row


def to_csv_bytes(rows: list[dict]) -> bytes:
    df = pd.DataFrame(rows, columns=WASABI_CSV_COLUMNS)
    buf = io.StringIO()
    df.to_csv(buf, index=False, encoding="utf-8-sig")
    return buf.getvalue().encode("utf-8-sig")


def _retry(func, label: str, max_retries: int = 3):
    for attempt in range(1, max_retries + 1):
        try:
            return func()
        except Exception as e:
            if attempt == max_retries:
                raise
            wait = 2 ** attempt
            st.warning(f"{label}：エラーが発生しました。{wait}秒後に再試行します… ({attempt}/{max_retries})")
            time.sleep(wait)


# ────────────────────────────────────────────────────────────
# メイン処理関数
# ────────────────────────────────────────────────────────────
def run_workflow(
    client: anthropic.Anthropic,
    item_id: str,
    image_data_list: list[dict],
    use_web_search: bool,
    progress_bar,
    status_text,
) -> dict:
    """5フローを順番に実行して最終結果を返す"""

    def update(step: int, total: int, msg: str):
        progress_bar.progress(step / total)
        status_text.markdown(f"**{msg}**")

    update(0, 5, "⏳ FLOW 1: 画像を分類中...")
    flow1 = _retry(
        lambda: classify_images(client, image_data_list, item_id),
        "FLOW 1"
    )

    update(1, 5, "🔍 FLOW 2: 商品名を特定中...")
    flow2 = _retry(
        lambda: identify_product(client, image_data_list, item_id, use_web_search),
        "FLOW 2"
    )

    update(2, 5, "📋 FLOW 3: 記載項目を抽出中...")
    flow3 = _retry(
        lambda: extract_item_fields(client, image_data_list, flow1, item_id),
        "FLOW 3"
    )

    update(3, 5, "📚 FLOW 4: 標準スペックを補完中...")
    flow4 = _retry(
        lambda: supplement_specs(client, flow2, flow3, item_id, use_web_search),
        "FLOW 4"
    )

    update(4, 5, "✍️ FLOW 5: 出品テキストを生成中...")
    flow5 = _retry(
        lambda: generate_final_output(client, image_data_list, flow2, flow3, flow4, item_id),
        "FLOW 5"
    )

    update(5, 5, "✅ 完了！")
    return {"flow1": flow1, "flow2": flow2, "flow3": flow3, "flow4": flow4, "flow5": flow5}


# ────────────────────────────────────────────────────────────
# 画像アップロードエリア
# ────────────────────────────────────────────────────────────
st.subheader("1. 商品画像をアップロード")

# 商品タブ（最大5商品を同時処理）
NUM_ITEMS = st.number_input(
    "処理する商品数",
    min_value=1,
    max_value=10,
    value=1,
    step=1,
    help="複数商品を一度に処理できます（最大10商品）",
)

item_configs = []
tabs = st.tabs([f"商品 {i+1}" for i in range(NUM_ITEMS)])

for i, tab in enumerate(tabs):
    with tab:
        col1, col2 = st.columns([1, 2])
        with col1:
            item_name = st.text_input(
                "商品ID（任意）",
                value=f"item{i+1:03d}",
                key=f"item_name_{i}",
                help="CSVの管理用ラベル。空欄でも動作します",
            )
        with col2:
            uploaded = st.file_uploader(
                "画像ファイル（複数選択可・最大20枚）",
                type=SUPPORTED_TYPES,
                accept_multiple_files=True,
                key=f"uploader_{i}",
                label_visibility="collapsed",
            )

        if uploaded:
            # サムネイルプレビュー
            cols = st.columns(min(len(uploaded), 5))
            for j, (col, uf) in enumerate(zip(cols, uploaded[:5])):
                with col:
                    st.image(uf, use_container_width=True, caption=uf.name)
            if len(uploaded) > 5:
                st.caption(f"…他 {len(uploaded) - 5} 枚")

        item_configs.append({"id": item_name or f"item{i+1:03d}", "files": uploaded or []})

st.divider()


# ────────────────────────────────────────────────────────────
# 生成ボタン
# ────────────────────────────────────────────────────────────
st.subheader("2. 生成する")

items_with_images = [cfg for cfg in item_configs if cfg["files"]]

if not items_with_images:
    st.info("上の「商品 1」タブで画像をアップロードしてください")
else:
    st.write(f"**{len(items_with_images)}商品** の画像がアップロードされています")

generate_btn = st.button(
    "🚀 出品テキストを生成する",
    type="primary",
    disabled=(not items_with_images or not api_key_input),
    use_container_width=True,
)

if not api_key_input:
    st.warning("左のサイドバーにAnthropicのAPIキーを入力してください")


# ────────────────────────────────────────────────────────────
# 生成処理
# ────────────────────────────────────────────────────────────
if generate_btn and items_with_images and api_key_input:
    client = anthropic.Anthropic(api_key=api_key_input)

    all_rows = []
    all_flow_results = []
    errors = []

    overall_progress = st.progress(0)
    overall_status = st.empty()

    for item_idx, cfg in enumerate(items_with_images):
        item_id = cfg["id"]
        overall_status.markdown(f"### 商品 {item_idx + 1} / {len(items_with_images)} ：{item_id}")

        with st.expander(f"📦 {item_id} の処理状況", expanded=True):
            progress_bar = st.progress(0)
            status_text = st.empty()

            try:
                image_data_list = files_to_image_data(cfg["files"])
                flow_results = run_workflow(
                    client, item_id, image_data_list, use_web_search,
                    progress_bar, status_text,
                )
                row = build_csv_row(flow_results["flow5"], image_data_list)
                row["__item_id__"] = item_id
                all_rows.append(row)
                all_flow_results.append({"item_id": item_id, **flow_results})
                st.success(f"✅ {item_id} 完了")

            except Exception as e:
                errors.append({"item_id": item_id, "error": str(e)})
                st.error(f"❌ {item_id} でエラーが発生しました: {e}")

        overall_progress.progress((item_idx + 1) / len(items_with_images))

    overall_status.empty()

    # ────────────────────────────────────────────────────────
    # 結果表示
    # ────────────────────────────────────────────────────────
    if all_rows:
        st.divider()
        st.subheader("3. 結果を確認してダウンロード")

        # 成功数サマリー
        col1, col2, col3 = st.columns(3)
        col1.metric("処理商品数", f"{len(items_with_images)}商品")
        col2.metric("成功", f"{len(all_rows)}商品", delta=None)
        col3.metric("失敗", f"{len(errors)}商品", delta=None if not errors else f"-{len(errors)}")

        # 商品ごとのプレビュー
        for flow_data in all_flow_results:
            item_id = flow_data["item_id"]
            f5 = flow_data["flow5"]
            f2 = flow_data["flow2"]

            with st.expander(f"📄 {item_id}：{f5.get('title_common', '')[:40]}...", expanded=(len(all_rows) == 1)):

                # 商品名特定状況
                result = f2.get("result", {})
                if result.get("is_identified"):
                    st.success(f"商品名：**{result.get('confirmed_product_name')}**　（根拠：{result.get('confidence_basis', '')}）")
                else:
                    st.warning(f"商品名：特定できませんでした（{result.get('non_identification_reason', '')}）")

                # 出品テキストプレビュー
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**タイトル①（共通・スニダン）**")
                    st.info(f5.get("title_common", ""))
                    st.markdown("**タイトル②（ヤフオク）**")
                    st.info(f5.get("title_yahoo_auction", ""))
                    st.markdown("**タイトル③（BUYMA）**")
                    st.info(f5.get("title_buyma", ""))
                    st.markdown("**コンディションランク**")
                    rank = f5.get("condition_rank", "")
                    rank_colors = {"S": "🟣", "A": "🔵", "B": "🟢", "C": "🟡", "D": "🔴"}
                    st.info(f"{rank_colors.get(rank, '')} {rank}")

                with col_b:
                    st.markdown("**商品説明**")
                    st.text_area("", value=f5.get("description", ""), height=150, key=f"desc_{item_id}", disabled=True)
                    st.markdown("**コンディション詳細**")
                    st.text_area("", value=f5.get("condition_detail", ""), height=100, key=f"cond_{item_id}", disabled=True)

                # 社内アラート（折りたたみ）
                with st.expander("🔒 社内用アラート（真贋・総評）", expanded=False):
                    st.warning(f5.get("internal_alert", ""))

        st.divider()

        # ──────────────────────────────────────────────
        # ダウンロードボタン
        # ──────────────────────────────────────────────
        st.subheader("📥 ダウンロード")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        col_dl1, col_dl2 = st.columns(2)

        # CSVダウンロード
        clean_rows = [{k: v for k, v in r.items() if k != "__item_id__"} for r in all_rows]
        csv_bytes = to_csv_bytes(clean_rows)

        with col_dl1:
            st.download_button(
                label="📊 CSVをダウンロード（ワサビスイッチ用）",
                data=csv_bytes,
                file_name=f"wasabi_output_{timestamp}.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
            )

        # JSONダウンロード（全フロー結果）
        json_data = json.dumps(
            {"processed_at": timestamp, "items": all_flow_results},
            ensure_ascii=False,
            indent=2,
        )
        with col_dl2:
            st.download_button(
                label="📋 詳細データをダウンロード（JSON）",
                data=json_data.encode("utf-8"),
                file_name=f"result_{timestamp}.json",
                mime="application/json",
                use_container_width=True,
            )

        # エラーがあれば表示
        if errors:
            st.divider()
            st.error(f"以下の商品は処理に失敗しました：")
            for err in errors:
                st.write(f"- **{err['item_id']}**：{err['error']}")
