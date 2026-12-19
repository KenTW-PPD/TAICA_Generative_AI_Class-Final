#  TAICA_生成式AI：文字與圖像生成的原理與實務_期末專案：行事曆 AI Agent - 以時序知識圖譜（Graphiti）作為長期記憶
 
## 介紹：
本專案是一個全本地端運作的行事曆 AI Agent。使用者用自然語言輸入行程或資訊，系統會把內容寫進 **Graphiti 時序知識圖譜**（儲存在 Neo4j），之後可以用對話查詢，並透過 **Gradio** 介面同時查看對話與月曆。
 
- LLM 與 Embedding 透過 OpenAI 相容端點呼叫（測試環境為 Ollama）。
- 事實帶有生效／失效時間，推論時能區分「目前有效」與「已成過去」的資訊。
- 行事曆只顯示有明確日期的行程，偏好、感受等一般記憶不會出現在月曆上。
 
### 測試環境
- LLM：Qwen3.5 9B（Ollama，context 16k）
- Embedding：bge-m3（1024 維）
- 圖資料庫：Neo4j（本機）
- Python：`<在此填入 Python 版本>`
 
### 核心功能
輸入會先經過一個 **Tool Tree 路由器**，由 LLM 判斷要走哪一個分支：
 
| 分支 | 說明 |
|---|---|
| `add_memory` | 新增資訊或行程。寫入前會先把「今天、明天、後天、下週三」等相對日期換成絕對日期，再存入 Graphiti；若內容是有明確日期的行程，同時建立行事曆事件 |
| `infer_from_memory` | 根據既有記憶回答問題（例如「我明天有空嗎」），會參考事實的生效／失效時間與目前時間 |
| `delete_memory` | 撤銷最新一筆記憶（限使用者明確指出剛剛是誤判），對應的行事曆事件也會一併刪除 |
| `invalid` | 空白、亂碼等無效輸入，不執行任何寫入或查詢 |
 
### 介面功能
- **對話分頁**：輸入訊息後會顯示走了哪個分支；`add_memory` 與 `infer_from_memory` 的回覆下方有「不符合」按鈕，按下後會用另一個分支重跑一次（新增改成查詢時，會先撤銷剛剛誤存的那筆）。
- **行事曆分頁**：月曆加當月事件表，可切換上／下個月，資料直接從 Neo4j 讀取，重新整理頁面不會消失；已過期的行程會淡化顯示。
 
## 專案結構：
``` text
<專案資料夾名稱>/
├── app.py                    # 啟動入口（Gradio 介面）
├── Agent.py                  # Graphiti 建立、Tool Tree 路由與各工具
├── calendar_view.py          # 月曆與事件表的繪製、從 Neo4j 讀取行程
├── OllamaNoThinkClient.py    # 針對 Ollama / Qwen 的 LLM client 客製化
├── config.py                 # 所有需要依個人環境修改的設定
├── requirements.txt
└── README.md
```
 
## 安裝與使用方式：
### 1. 前置準備
1. 安裝並啟動 **Neo4j**，記下連線網址、帳號與密碼。
2. 準備 **LLM 與 Embedding 服務**。設計上支援任何 OpenAI 相容端點（本機的 Ollama、LM Studio、vLLM，或雲端服務），LLM 與 Embedding 需在同一個端點；但本專案只在 Ollama 上測試過。
   - 使用本機 Ollama：安裝並啟動後，下載模型，例如：
     ```bash
     ollama pull bge-m3
     ollama pull <你的 LLM 模型>
     ```
   - 使用其他服務：不需要這一步，直接在下一節的 `config.py` 填入該服務的網址、API key 與模型名稱，並參考「使用其他模型時的注意事項」調整相容性開關。
3. 安裝套件：
   ```bash
   pip install -r requirements.txt
   ```
 
### 2. 修改 `config.py`
打開 `config.py`，把 `<在此輸入...>` 的欄位換成自己的設定：
 
| 設定 | 說明 |
|---|---|
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | Neo4j 連線資訊（預設埠通常是 `bolt://localhost:7687`） |
| `LLM_URL` | OpenAI 相容端點，Ollama 通常是 `http://localhost:11434/v1` |
| `LLM_API_KEY` | Ollama 不檢查，填任意字串即可；其他服務請填真正的 key |
| `LLM_MODEL` | 你的 Ollama 裡實際存在的模型名稱 |
| `EMBED_MODEL` / `EMBED_DIM` | Embedding 模型與其維度，**`EMBED_DIM` 要填數字（例如 `1024`），不要加引號**，且必須與模型一致 |
 
其他參數（時區、檢索筆數、Gradio 埠號、月曆外觀等）都有預設值，需要時再調整。
 
> 更換 Embedding 模型後，舊資料的向量無法沿用，需要清空圖資料庫重建。
 
### 3. 啟動
```bash
python app.py
```
瀏覽器開啟 `http://127.0.0.1:7860`（可在 `config.py` 修改）。第一次啟動會自動建立 Neo4j 所需的索引。
 
### 4. 操作範例
1. 輸入「明天下午三點要跟教授開會」→ 走 `add_memory`，行事曆分頁會出現這筆行程。
2. 輸入「我後天有什麼行程」→ 走 `infer_from_memory`，依記憶回答。
3. 如果分支判斷錯了，按「不符合」改用另一個分支重跑。
 
## 使用其他模型時的注意事項
本專案只在 **Ollama + Qwen3.5** 上測試過。`OllamaNoThinkClient.py` 與 `config.py` 中的下列設定是針對這個組合：
 
- `DISABLE_THINKING`：送出 `reasoning_effort="none"`，關閉 Qwen 的思考模式。
- `OLLAMA_NUM_CTX`：Ollama 專屬的 context 長度參數。
- `USE_OLLAMA_CLIENT`：是否使用自訂的 client；關閉後改用 Graphiti 原本的 client。
 
若換模型或換服務後出現 400 或參數錯誤，請先把 `USE_OLLAMA_CLIENT`、`DISABLE_THINKING` 設成 `False`，並把 `OLLAMA_NUM_CTX` 設成 `None`。
 
## 已知限制：
- **只支援 Neo4j**：行事曆相關功能含 Neo4j 專屬的 Cypher 查詢，不支援其他圖資料庫。
- **LLM、Embedding、Reranker 共用同一個端點**（`LLM_URL`、`LLM_API_KEY`）。
- **相對日期換算只涵蓋中文**：今天、明天、後天、大後天、昨天、前天，以及「這週／下週＋星期幾」。「下個月」「週末」等說法不會被轉換。
- **本地小模型的穩定度有限**：9B 模型在實體抽取時，偶爾會把日期抽成獨立的節點；判斷「這句話是在更正哪一筆行程」也可能出錯，出錯時會被當成新增。這些情況不影響月曆與推論的結果，換較大的模型可改善。
- **更正行程時，舊行程只會從月曆移除**，Graphiti 中舊事實不一定會被標記失效。
- 每次新增記憶會多呼叫一次 LLM 判斷是否為行程，在本地模型上會有等待時間。
 
