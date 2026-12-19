from datetime import timedelta, timezone

# --- Neo4j ---
NEO4J_URI = "<在此輸入Neo4j Url>" 
NEO4J_USER = "<在此輸入Neo4j User name>"
NEO4J_PASSWORD = "<在此輸入Neo4j User password>"

LLM_URL = "<在此輸入LLM url>"
LLM_API_KEY = "<在此輸入API KEY>"

LLM_MODEL = "<在此輸入LLM model>"
EMBED_MODEL = "<在此輸入Embedding model>"
EMBED_DIM = '<在此輸入 Embedding dim>'

# 換模型後若出現 400 / 參數錯誤，先把前兩項改成 False
USE_OLLAMA_CLIENT = True                     # 是否使用自訂的 OllamaNoThinkClient
DISABLE_THINKING = True                      # 送出 reasoning_effort="none"（關閉 Qwen 思考模式）
OLLAMA_NUM_CTX = 16384                       # Ollama 專屬；設成 None 代表不送這個參數


def llm_extra_body() -> dict:
    """所有 chat.completions.create 的 extra_body 都從這裡取，避免漏改。"""
    body: dict = {}
    if DISABLE_THINKING:
        body["reasoning_effort"] = "none"
    if OLLAMA_NUM_CTX:
        body["options"] = {"num_ctx": OLLAMA_NUM_CTX}
    return body


# --- 時區（固定時差，預設台灣 UTC+8）---
TZ_OFFSET_HOURS = 8
TZ = timezone(timedelta(hours=TZ_OFFSET_HOURS))

# --- LLM 生成參數 ---
LLM_MAX_TOKENS = 4096
LLM_TEMPERATURE = 0.0
CLIENT_MAX_TOKENS = 2048
JSON_RETRIES = 2

# --- 檢索 / 行程 ---
SEARCH_TOP_K = 5
CALENDAR_CONTEXT_LIMIT = 20

# --- Gradio 啟動 ---
GRADIO_HOST = "127.0.0.1"
GRADIO_PORT = 7860
GRADIO_SHARE = False

# ==================== 三、外觀 / 文字 ====================
CALENDAR_FIRST_WEEKDAY = 6                   # 0=週一 ... 6=週日
CALENDAR_MAX_EVENTS_PER_DAY = 3              # 月曆每格最多顯示筆數

EMPTY_MEMORY_REPLY = "找不到相關的記憶"
INVALID_INPUT_REPLY = (
    "這筆輸入屬於無效或不完整的需求，未執行記憶寫入或查詢。"
    "請輸入要記住的內容、要搜尋的歷史關鍵字，或需要依記憶回答的問題。"
)