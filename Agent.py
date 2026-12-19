import asyncio
import json
import re
from datetime import datetime, timedelta
from openai import AsyncOpenAI

from graphiti_core import Graphiti
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.nodes import EpisodeType
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

from typing import Any, Literal

from OllamaNoThinkClient import OllamaNoThinkClient

from config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER
from config import LLM_MODEL, LLM_URL, EMBED_MODEL, EMBED_DIM, LLM_API_KEY
from config import LLM_MAX_TOKENS, LLM_TEMPERATURE
from config import USE_OLLAMA_CLIENT, EMPTY_MEMORY_REPLY, INVALID_INPUT_REPLY
from config import llm_extra_body
from config import SEARCH_TOP_K, CALENDAR_CONTEXT_LIMIT
from config import TZ, TZ_OFFSET_HOURS

# 建立一個 Graphiti 實例，並設定 Ollama LLM 與 Embedding Client，以及 Neo4j Driver
def build_graphiti() -> Graphiti:
    # 1. 設定圖資料庫 Driver（預設本地 Neo4j）
    driver = Neo4jDriver(
        uri=NEO4J_URI,
        user=NEO4J_USER,
        password=NEO4J_PASSWORD,
    )

    # 2. 設定本地 Ollama LLM Client（走 OpenAI 相容端點）
    llm_config = LLMConfig(
        api_key=LLM_API_KEY,
        model=LLM_MODEL,
        small_model=LLM_MODEL,
        base_url=LLM_URL,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
    )
    if USE_OLLAMA_CLIENT:
        llm_client = OllamaNoThinkClient(config=llm_config)
    else:
        from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
        llm_client = OpenAIGenericClient(config=llm_config)

    # 3. 設定本地 Ollama Embedding Client
    embedder_config = OpenAIEmbedderConfig(
        api_key=LLM_API_KEY,
        embedding_model=EMBED_MODEL,
        embedding_dim=EMBED_DIM,
        base_url=LLM_URL,
    )
    embedder = OpenAIEmbedder(config=embedder_config)

    # 4.  cross_encoder 使用本地 Ollama
    cross_encoder = OpenAIRerankerClient(
        client=AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_URL),
        config=llm_config,
    )

    
    return Graphiti(
        graph_driver=driver,
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=cross_encoder,)

# 時區轉換
_WEEK = "一二三四五六日"
_WD = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}

# 用於 "行事曆顯示" 部分
def _fmt(d) -> str:
    return f"{d.strftime('%Y-%m-%d')}（星期{_WEEK[d.weekday()]}）"


def resolve_relative_dates(text: str, now: datetime | None = None) -> str:
    """把 今天/明天/後天、這週X/下週X 換成絕對日期"""
    today = (now or datetime.now(TZ)).date()

    def week_repl(m):
        offset = 7 if m.group(1) == "下" else 0
        monday = today - timedelta(days=today.weekday()) + timedelta(days=offset)
        return _fmt(monday + timedelta(days=_WD[m.group(2)]))

    text = re.sub(r"(下|這|本)(?:週|周|星期|禮拜)([一二三四五六日天])", week_repl, text)

    days = {"大後天": 3, "後天": 2, "明天": 1,
            "今天": 0, "昨天": -1, "前天": -2}
    for word, delta in days.items():
        text = text.replace(word, _fmt(today + timedelta(days=delta)))
    return text

EVENT_PROMPT = '''
你是行事曆事件抽取器。現在時間：{now}。
目前已有的行程（編號. 日期 時間 標題）：
{existing}

判斷下列文字對行事曆的影響，只輸出 JSON，不要多餘文字：
{"action": "add | replace | cancel | none", "target": 行程編號或null, "title": "簡短標題", "date": "YYYY-MM-DD 或 null", "time": "HH:MM 或 null"}

action 定義：
- add：新增一筆有明確日期的行程（開會、考試、聚餐、截止日等）
- replace：使用者在更正或改期「已有行程」中的某一筆（例如「不對，是後天」「改到下午四點」），target 填該行程編號，date/time 填更正後的值
- cancel：取消已有行程中的某一筆，target 填編號
- none：偏好、感受、過去的事、沒有明確日期的資訊
規則：
- 文字中的日期若已是絕對日期，直接使用，不要自行推算
- 只有日期沒有時刻時，time 填 null
文字：{text}
'''
async def list_calendar_events(graphiti: Graphiti, limit: int = CALENDAR_CONTEXT_LIMIT) -> list[dict]:
    """今天起的行程，給抽取器判斷更正 / 取消的對象"""
    today = datetime.now(TZ).strftime("%Y-%m-%d")
    recs, _, _ = await graphiti.driver.execute_query(
        """
        MATCH (c:CalendarEvent) WHERE c.start >= $today
        RETURN c.uuid AS uuid, c.title AS title, c.start AS start, c.all_day AS all_day
        ORDER BY c.start LIMIT $limit
        """,
        today=today, limit=limit,
    )
    return [dict(r) for r in recs]

async def extract_event(text: str, existing: list[dict], client: AsyncOpenAI | None = None) -> dict | None:
    own = client is None
    llm = client or AsyncOpenAI(base_url=LLM_URL, api_key=LLM_API_KEY)
    now = datetime.now(TZ)
    now_str = f"{now.strftime('%Y-%m-%d %H:%M')}（星期{_WEEK[now.weekday()]}）"
    listing = "\n".join(
        f"{i}. {e['start'][:10]} {'全天' if e['all_day'] else e['start'][11:16]} {e['title']}"
        for i, e in enumerate(existing, 1)
    ) or "（無）"
    try:
        resp = await llm.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": EVENT_PROMPT
                       .replace("{now}", now_str)
                       .replace("{existing}", listing)
                       .replace("{text}", text)}],
            temperature=0.0,
            extra_body=llm_extra_body(),
        )
        data = _parse_router_json(resp.choices[0].message.content or "")
        action = data.get("action")
        if action not in ("add", "replace", "cancel"):
            return None

        target = None
        if action in ("replace", "cancel"):
            try:
                target = existing[int(data["target"]) - 1]
            except (KeyError, TypeError, ValueError, IndexError):
                if action == "cancel":
                    return None          # 找不到要取消的對象
                action = "add"           # 找不到要更正的對象，當成新增

        if action == "cancel":
            return {"action": "cancel", "target": target}

        date, time_ = data.get("date"), data.get("time")
        datetime.strptime(date, "%Y-%m-%d")
        if time_:
            datetime.strptime(time_, "%H:%M")
        elif target and not target["all_day"]:
            time_ = target["start"][11:16]   # 只改日期時，沿用原本的時刻

        title = str(data.get("title") or (target["title"] if target else text))[:80]
        return {"action": action, "title": title, "date": date, "time": time_, "target": target}
    except Exception:
        return None
    finally:
        if own:
            await llm.close()


async def save_calendar_event(graphiti: Graphiti, episode_name: str, ev: dict) -> None:
    # 更正 / 取消：先刪掉舊的那筆
    if ev.get("target"):
        await graphiti.driver.execute_query(
            "MATCH (c:CalendarEvent {uuid: $u}) DETACH DELETE c", u=ev["target"]["uuid"]
        )
    if ev["action"] == "cancel":
        return

    start = datetime.strptime(
        f"{ev['date']} {ev['time'] or '00:00'}", "%Y-%m-%d %H:%M"
    ).replace(tzinfo=TZ)
    await graphiti.driver.execute_query(
        """
        MATCH (ep:Episodic {name: $ep_name})
        CREATE (:CalendarEvent {
            uuid: randomUUID(), title: $title, start: $start,
            all_day: $all_day, episode_uuid: ep.uuid
        })
        """,
        ep_name=episode_name, title=ev["title"],
        start=start.isoformat(), all_day=ev["time"] is None,
    )



RESPONSE_PROMPT = '''
你是一個依據時序知識圖譜記憶進行推理與回答的助手。
以下是使用者的問題與相關記憶：
user_query:{content},
memories:{memories_json}
time_now:{time_now}
請嚴格遵守以下規則：
1. 只依據提供的記憶事實（`fact`）與時間欄位（`valid_at`、`invalid_at`）回答問題。
2. 若 `invalid_at` 不是 `None` 且不是 `null`，代表該事實已失效，只能用於說明過去歷史，不能當作目前狀態。
3. 若檢索結果為空或找不到與問題直接相關的事實，請明確回答「目前記憶中沒有相關資訊」，不要自行推測或補充未提及的原因。
'''
# Tools
async def _sreach_fect(graphiti: Graphiti, query: str, top_k: int = SEARCH_TOP_K) -> str:
    edges = await graphiti.search(query) # 找出相似的 事實 edge/實體 node ，使用餘弦相似度計算並排序
    selected_edges = edges[:top_k]  # 取前 top_k 筆結果
    formatted = []

    def _to_tw(dt):
        return str(dt.astimezone(TZ)) if dt else "None"

    for edge in selected_edges:
        formatted.append({
            "fact": getattr(edge, "fact", str(edge)),
            "valid_at": _to_tw(getattr(edge, "valid_at", None)),
            "invalid_at": _to_tw(getattr(edge, "invalid_at", None)),
            "source_episodes": getattr(edge, "episodes", []),
        })
    return json.dumps(formatted, ensure_ascii=False, indent=2)

# Delete Memory Tool
async def delete_episode_tool(graphiti: Graphiti) -> str:
    # 抓取最新的Episode
    query = """
    MATCH (ep:Episodic)
    RETURN
      ep.uuid AS uuid,
      ep.name AS name,
      ep.content AS content
    ORDER BY ep.created_at DESC
    LIMIT 1
    """

    rec, _, _ = await graphiti.driver.execute_query(query)

    if not rec:
        return json.dumps(
            {
                "deleted":False,
                "reason":"沒有任何Episode可刪除",
            },
            ensure_ascii=False,
            indent=2,
        )
    newest_ep = rec[0]
    uuid = newest_ep['uuid']
    await graphiti.remove_episode(episode_uuid=uuid)

    # 刪除行事曆內容
    await graphiti.driver.execute_query(
        "MATCH (c:CalendarEvent {episode_uuid: $uuid}) DETACH DELETE c", uuid=uuid
    )
    return json.dumps(
        {
            "deleted":True,
            "uuid":uuid,
            "content":newest_ep['content']
        },
        ensure_ascii=False,
        indent=2
    )


#  Add New Episode Tool
async def add_episode_tool(graphiti: Graphiti, new_ep: str, client:AsyncOpenAI) -> str: 
    body = resolve_relative_dates(new_ep)
    ref = datetime.now(tz=TZ)
    name = f"user_input_{ref.strftime('%Y%m%d_%H%M%S_%f')}"

    await graphiti.add_episode(
        name=name,
        episode_body=body,
        source_description='user_input',
        reference_time=ref,
        source=EpisodeType.text,
    )
    print(f"新增完畢，{ref}")

    existing = await list_calendar_events(graphiti)
    ev = await extract_event(body, existing, client)
    if ev:
        await save_calendar_event(graphiti, name, ev)
    
    return json.dumps(
        {
            "status": "ok",
            "name": name,
            "reference_time": ref.isoformat(),
        },
        ensure_ascii=False,)

# Inference Tool
async def search_memory_to_inference_tool(graphiti: Graphiti, query: str, client: AsyncOpenAI | None = None,) -> str:
    # 防client不存在導致出錯
    own_client = client is None 
    llm_client = client or AsyncOpenAI(base_url=LLM_URL, api_key=LLM_API_KEY)

    
    memories_json = await _sreach_fect(graphiti, resolve_relative_dates(query), top_k=SEARCH_TOP_K)    

    now = datetime.now(tz=TZ)
    weekdays = "一二三四五六日"
    time_now = f"{now.strftime('%Y-%m-%d %H:%M')}（UTC{TZ_OFFSET_HOURS:+d}，星期{weekdays[now.weekday()]}）"

    # 沒有記憶的防呆
    try:
        parsed_memories = json.loads(memories_json)
    except json.JSONDecodeError:
        parsed_memories = []

    if not parsed_memories:
        return EMPTY_MEMORY_REPLY
    try:
        resp = await llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (RESPONSE_PROMPT.replace("{content}", query).replace("{memories_json}", memories_json).replace("{time_now}",time_now)),
                },
            ],
            temperature=0.0,
            extra_body=llm_extra_body(),
        )
        return (resp.choices[0].message.content or "").strip()    
    finally:
        if own_client:
            await llm_client.close()

# Tool Tree
TOOL_TREE_PROMPT = '''
你是 AI Agent 行事曆的 Tool Tree 路由器。請根據使用者輸入，判斷要走哪一個分支，只能輸出 JSON，不要加任何多餘文字與符號：

四個分支定義：
1. "add_memory"：使用者提供新資訊、決策、狀態變更，或要求記住某件事。
2. "delete_memory"：僅限使用者明確指出剛剛是「LLM 誤判」而把不該存的內容加入新記憶，要求撤銷/刪除最新一筆 Episode 時使用；若只是使用者自己講錯或行程變更，請選 "add_memory"。
3. "infer_from_memory"：使用者提出需要根據既有記憶進行查詢、時間衝突判斷、排程確認或回答具體問題。
4. "invalid"：空白、亂碼、純符號、無意義字元，或無法處理的無效需求。

輸出格式：
{
  "intent": "add_memory | delete_memory | infer_from_memory | invalid",
  "query": "若為 infer_from_memory，填入精簡檢索關鍵字；否則為 null",
  "reason": "簡短判斷理由"
}
以下是使用者需求:
{user_query}
'''

# 限制工具名稱為特定字串
IntentType = Literal["add_memory", "delete_memory", "infer_from_memory", "invalid"]


# 將對話轉為特定格式的 JSON，方便 Tool Tree 判斷
def _parse_router_json(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {"intent": "invalid", "query": None, "reason": "模型回傳空白"}

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if brace:
            text = brace.group(0)

    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {"intent": "invalid", "query": None, "reason": "非 JSON 物件"}
    except json.JSONDecodeError:
        return {"intent": "invalid", "query": None, "reason": "JSON 解析失敗"}

# LLM 路由選擇
async def route_tool_tree(
    user_input: str,
    client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """判斷使用者輸入應走 Tool Tree 的哪一個分支"""
    # 清理Query
    cleaned = (user_input or "").strip()
    if len(cleaned) < 2 or re.fullmatch(r"[\W_]+", cleaned):
        return {
            "intent": "invalid",
            "query": None,
            "reason": "輸入過短或僅包含符號",
        }

    owns_client = client is None
    llm_client = client or AsyncOpenAI(base_url=LLM_URL, api_key=LLM_API_KEY)

    try:
        resp = await llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "user", "content": TOOL_TREE_PROMPT.replace("{user_query}", cleaned)},
            ],
            temperature=0.0,
            extra_body=llm_extra_body(),
        )
        # 抓取特定部分(message)
        raw = (resp.choices[0].message.content or "").strip()
        data = _parse_router_json(raw)

        # intent:選擇工具
        intent = data.get("intent", "invalid")
        if intent not in ("add_memory", "delete_memory", "infer_from_memory", "invalid"):
            intent = "invalid"

        raw_query = data.get("query")
        query: str | None = raw_query.strip() if isinstance(raw_query, str) and raw_query.strip() else None
        if intent == "infer_from_memory" and not query:
            query = cleaned
        elif intent != "infer_from_memory":
            query = None

        return {
            "intent": intent,
            "query": query,
            "reason": str(data.get("reason", "")),
        }
    finally:
        if owns_client:
            await llm_client.close()

# 真正執行工具選擇地
async def run_tool_tree(
    graphiti: Graphiti,
    user_input: str,
    client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """執行完整 Tool Tree 路由與對應工具分支"""
    route = await route_tool_tree(user_input=user_input, client=client)
    intent: IntentType = route["intent"]
    query: str = route["query"]

    print(f"[Tool Tree] intent={intent} | query={query!r} | reason={route['reason']}")

    if intent == "add_memory":
        result = await add_episode_tool(graphiti=graphiti, new_ep=user_input.strip(), client=client)
        return {"intent": intent, "output": result}

    if intent == "infer_from_memory":
        result = await search_memory_to_inference_tool(graphiti=graphiti, query=query, client=client)
        return {"intent": intent, "output": result}

    if intent == "delete_memory":
        result = await delete_episode_tool(graphiti=graphiti)
        return {'intent': intent, "output": result}

    return {
        "intent": "invalid",
        "output": INVALID_INPUT_REPLY,
    }

# 測試用 終端機文字輸入
async def main() -> None:
    # 建立 Graphiti 實例
    graphiti = build_graphiti()
    # 建立對話機器人
    client = AsyncOpenAI(base_url=LLM_URL, api_key=LLM_API_KEY)

    test_query = input("輸入：").strip()
    
    try:
        result = await run_tool_tree(graphiti=graphiti, user_input=test_query, client=client)
        print(f"{result['output']}")
        '''
        for query in test_query:
            print(f"\n\n==== 測試輸入: {query} ====")
            result = await run_tool_tree(graphiti=graphiti, user_input=query, client=client)
            print(f"結果: {result['output']}")
        '''
    finally:
        await graphiti.close()
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())