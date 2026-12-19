import asyncio
import json
import gradio as gr
from openai import AsyncOpenAI

from Agent import (
    build_graphiti,
    run_tool_tree,
    add_episode_tool,
    delete_episode_tool,
    search_memory_to_inference_tool,
    LLM_URL,LLM_API_KEY
)
from datetime import datetime

from calendar_view import fetch_events, build_month_html, month_rows

from config import TZ, GRADIO_HOST, GRADIO_PORT, GRADIO_SHARE

_graphiti = None
_client = None
_init_lock = asyncio.Lock()

# 只有這兩種任務有「另一個任務」可以換
FLIPPABLE = ("add_memory", "infer_from_memory")


async def get_deps():
    """第一次呼叫時才建立，確保 Neo4j driver 綁在 Gradio 的 event loop 上"""
    global _graphiti, _client
    async with _init_lock:
        if _graphiti is None:
            _graphiti = build_graphiti()
            await _graphiti.build_indices_and_constraints()
            _client = AsyncOpenAI(base_url=LLM_URL, api_key=LLM_API_KEY)
    return _graphiti, _client


def format_output(intent: str, output: str) -> str:
    if intent == "add_memory":
        return "已記住這筆資訊。"
    if intent == "delete_memory":
        try:
            data = json.loads(output)
            if data.get("deleted"):
                return f"已刪除最新一筆記憶：{data.get('content')}"
            return f"{data.get('reason')}"
        except json.JSONDecodeError:
            return output
    return output


async def on_submit(message: str, history: list, last: dict | None):
    message = (message or "").strip()
    if not message:
        yield history, "", gr.update(visible=False), last
        return

    history = history + [{"role": "user", "content": message}]
    # 先顯示使用者訊息、清空輸入框、收起上一輪的確認列
    yield history, "", gr.update(visible=False), None

    graphiti, client = await get_deps()
    result = await run_tool_tree(graphiti=graphiti, user_input=message, client=client)
    intent = result["intent"]

    reply = f"`[{intent}]`\n\n{format_output(intent, result['output'])}"
    history = history + [{"role": "assistant", "content": reply}]

    can_confirm = intent in FLIPPABLE
    new_last = {"query": message, "intent": intent} if can_confirm else None
    yield history, "", gr.update(visible=can_confirm), new_last


def on_ok(last):
    return gr.update(visible=False), None

def shift(ym, delta):
    y, m = ym
    m += delta
    if m == 0:
        y, m = y - 1, 12
    elif m == 13:
        y, m = y + 1, 1
    return (y, m)


async def refresh(ym):
    graphiti, _ = await get_deps()
    events = await fetch_events(graphiti)
    return build_month_html(events, *ym), month_rows(events, *ym), ym


async def prev_month(ym):
    return await refresh(shift(ym, -1))


async def next_month(ym):
    return await refresh(shift(ym, +1))


async def this_month(_):
    now = datetime.now(TZ)
    return await refresh((now.year, now.month))


async def on_wrong(history: list, last: dict | None):
    if not last:
        yield history, gr.update(visible=False), None
        return

    # 先收起確認列，避免重複點擊
    yield history, gr.update(visible=False), None

    graphiti, client = await get_deps()
    query, intent = last["query"], last["intent"]

    if intent == "add_memory":
        # add_memory -> inference：先撤銷誤存的那筆，再改走推論
        deleted = json.loads(await delete_episode_tool(graphiti=graphiti))
        if deleted.get("deleted"):
            note = f"已撤銷誤存的記憶：{deleted.get('content')}"
        else:
            note = f"撤銷失敗：{deleted.get('reason')}"
        answer = await search_memory_to_inference_tool(graphiti=graphiti, query=query, client=client)
        text = f"`[add_memory → infer_from_memory]`\n\n{note}\n\n{answer}"
    else:
        # inference -> add_memory：把原始輸入當成新記憶寫入
        await add_episode_tool(graphiti=graphiti, new_ep=query, client=client)
        text = "`[infer_from_memory → add_memory]`\n\n已記住這筆資訊。"

    history = history + [{"role": "assistant", "content": text}]
    yield history, gr.update(visible=False), None


with gr.Blocks(title="行事曆 AI Agent") as demo:
    gr.Markdown("# 行事曆 AI Agent")
    now = datetime.now(TZ)
    ym = gr.State((now.year, now.month))
    last = gr.State(None)

    with gr.Tabs():
        with gr.Tab("對話"):
            gr.Markdown("輸入要記住的事、要查詢的問題，或說「剛剛 LLM 誤判，請刪除」。")
            chatbot = gr.Chatbot(height=450)
            box = gr.Textbox(placeholder="輸入訊息後按 Enter", show_label=False)
            with gr.Row(visible=False) as confirm_row:
                gr.Markdown("這次的任務判斷符合你的需求嗎？")
                wrong_btn = gr.Button("不符合")

        with gr.Tab("行事曆"):
            with gr.Row():
                prev_btn = gr.Button("◀ 上個月")
                today_btn = gr.Button("本月")
                next_btn = gr.Button("下個月 ▶")
                refresh_btn = gr.Button("🔄 重新整理")
            cal_html = gr.HTML()
            table = gr.Dataframe(
                headers=["時間", "事件", "狀態"],
                interactive=False, wrap=True,
            )

    cal_outs = [cal_html, table, ym]

    # 對話
    box.submit(on_submit, [box, chatbot, last], [chatbot, box, confirm_row, last]) \
       .then(refresh, [ym], cal_outs)
    # ok_btn.click(on_ok, [last], [confirm_row, last])
    wrong_btn.click(on_wrong, [chatbot, last], [chatbot, confirm_row, last]) \
             .then(refresh, [ym], cal_outs)

    # 日曆
    prev_btn.click(prev_month, [ym], cal_outs)
    next_btn.click(next_month, [ym], cal_outs)
    today_btn.click(this_month, [ym], cal_outs)
    refresh_btn.click(refresh, [ym], cal_outs)

    # 頁面載入（含重整）時直接從 Neo4j 讀
    demo.load(refresh, [ym], cal_outs)

if __name__ == "__main__":
    demo.launch(server_name=GRADIO_HOST, server_port=GRADIO_PORT, share=GRADIO_SHARE)