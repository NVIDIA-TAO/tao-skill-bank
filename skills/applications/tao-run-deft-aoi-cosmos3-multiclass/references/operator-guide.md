# 多類別 DEFT 操作指南

適用於 `tao-run-deft-aoi-cosmos3-multiclass`。每筆輸入是一張 AOI 待測圖和一張 Golden 參考圖，模型回答正常或一個缺陷代碼。

> 驗證狀態　本文已依離線測試整理。GPU 訓練、平台日誌及完整部署流程仍待實機驗收。

## 1. 準備工作區

將下列檔案放到執行主機可讀取的同一個目錄。範例使用 `~/workspace`。先確認執行環境已安裝包含多類別 Skill 的完整 TAO Skill Bank。

```text
workspace/
├── annotations/
│   ├── proxy_kpi.json
│   ├── benchmark_kpi.json
│   └── mining_pool.json
└── images/
    ├── p001.png
    ├── b001.png
    ├── m001.png
    └── golden/images/
        └── ref01.png
```

| 檔案 | 放什麼 | 何時使用 |
|---|---|---|
| `proxy_kpi.json` | 能代表現場狀況的已標註配對 | 初始評估及每輪評估。分析錯誤，決定下一輪要找哪些樣本。 |
| `benchmark_kpi.json` | 獨立保留、涵蓋目標類別的已標註配對 | 選定最佳模型後做最終評估。 |
| `mining_pool.json` | 可用於訓練的候選配對，可含已製作好的合成樣本 | 每輪從中選取新樣本。 |

三份清單的 AOI 待測圖不能重疊，複製或改名也算重疊。相同 Golden 可以重用。同一來源裁出的多個區域請放在同一個集合。請勿將已用於訓練的樣本放入評估集。執行期間不要更動任何輸入。無須事先準備每輪 Train JSON、模型設定 TOML 或 AnomalyGen 目錄。

### 一筆資料怎麼寫

每個檔案都是非空的 JSON 陣列。以下示範 Proxy 的一筆資料。實際評估集請包含所有要計算 KPI 的類別。

```json
[
  {
    "id": "p001",
    "images": ["images/p001.png", "images/golden/images/ref01.png"],
    "conversations": [
      {"from": "human", "value": "Compare AOI with Golden. Return exactly one of OK, NG BUBBLE, NG PARTICLE."},
      {"from": "gpt", "value": "NG BUBBLE"}
    ]
  }
]
```

- 第一張固定是 **AOI 待測圖**，第二張是 **Golden 參考圖**。路徑從 workspace 根目錄算起。
- 三份清單使用一致的問題及完整選項。最後一個 `value` 填入正確答案。正常或 Not Found 使用 `OK`。缺陷使用 `NG`、一個空格及大寫代碼，例如 `NG SHORT_BY_PARTICLE`。請勿只填 `NG`。
- Proxy 與 Benchmark 每筆都要有檔案內唯一的 `id`。Mining Pool 建議同樣提供。建議使用英數字、底線和連字號。
- 下表展示另外兩份清單如何替換範例欄位。每份各自保留外層方括號，加入多筆時用逗號分隔。實際答案依照影像標註填寫。

| 清單 | id | 第一張影像 | 第二張影像 | 範例答案 |
|---|---|---|---|---|
| Benchmark | b001 | images/b001.png | images/golden/images/ref01.png | OK |
| Mining Pool | m001 | images/m001.png | images/golden/images/ref01.png | NG PARTICLE |

## 2. 在 Codex 中啟動

只檢查資料時，輸入「請使用多類別 DEFT 檢查 ~/workspace，列出每一組的類別與筆數，先不要訓練。」

準備好執行時，若要由系統引導設定 KPI，輸入以下指令。

> Run DEFT on ~/workspace.

若已知道目標，直接把條件放進指令。

> Run multi-class DEFT on ~/workspace. Target Normal precision ≥ 98% and each defect recall ≥ 90%.

請核對選用的是 `tao-run-deft-aoi-cosmos3-multiclass`。確認畫面上的三組筆數、類別代碼、平台、GPU、最大輪數和 KPI。若想避免模型很少判為正常，可再要求 Normal Recall 至少 80%。上述數字僅供示範。

**請保留這次的結果目錄及工作 ID。** 看到檢查通過代表資料格式可用。看到平台工作 ID 且狀態為 running，才表示該工作已開始。起始工作通常是評估，訓練要等到選樣完成後才會出現。

## 3. 每一輪會產生什麼

以下路徑相對於本次結果目錄。第 1 輪為 `iter1`，第 2 輪為 `iter2`，依此類推。

| 階段 | 產物 | 怎麼判讀 |
|---|---|---|
| 初始化 | `deft_state.json`、`run.log`、`DEFT_REPORT.html` | 先確認本次目標與狀態。執行中的報告只是目前進度。 |
| 初始評估 | `baseline/proxy/predictions.json`、`metrics.json` | 基礎模型在 Proxy 上的逐筆答案與指標。尚未開始微調。 |
| 選樣 | `iter1/mining/selected.json` | 本輪新增的待測圖、對應 Proxy 錯誤 ID、相似度與優先次序。 |
| 組訓練集 | `iter1/assemble/train.json` | 本輪實際訓練清單，含先前保留的樣本。第二輪起累積數量通常大於本輪新增量。 |
| LoRA 訓練 | `iter1/train/` | 完成後檢查模型 checkpoint 和訓練設定。僅有空目錄無法證明訓練成功。 |
| 再評估 | `iter1/proxy/predictions.json`、`metrics.json` | 查看各類別變化、混淆矩陣和錯誤 ID，決定是否繼續。 |
| 最終驗證 | `benchmark/predictions.json`、`benchmark/metrics.json` | 使用選定模型。最好的模型可能是較早輪次或基礎模型。 |
| 完成 | `DEFT_REPORT.html` | 直接用瀏覽器開啟。先看 Benchmark 判定，再追溯各輪。 |

若初始 Proxy 就達標，可以直接進入 Benchmark，沒有 `iter1/train/` 是正常的。若候選池已無合適樣本、提早達標或到達輪數上限，後續輪次不會建立。若工作失敗，已完成的階段仍保留，尚未執行的階段不會有結果。

## 4. 看 log、找問題與續跑

在執行主機的終端機貼上下列指令，依提示貼入本次結果目錄的**絕對路徑**。

```bash
read -r -p '本次結果目錄 > ' RESULTS_DIR
cd "$RESULTS_DIR" && tail -n 20 run.log
```

持續追蹤使用 `tail -f run.log`。按 Ctrl+C 只停止這個畫面的追蹤。查看所有錯誤可用 `grep -n 'ERROR' run.log`。下列為階段紀錄範例。

```text
iteration=0 committed=proxy next=mine Proxy below target
iteration=1 committed=mine next=train Awaiting completed LoRA checkpoint
iteration=1 committed=train next=proxy Awaiting checkpoint Proxy predictions
iteration=1 committed=proxy next=benchmark Proxy passed
iteration=1 committed=benchmark next=complete Proxy passed · Benchmark below target
```

`committed` 是剛完成的步驟，`next` 是下一步。最後一行表示流程已完成，獨立評估仍有指標未達標。`run.log` 記錄階段切換，不會逐步列出訓練 loss。若一段時間沒有新行，先查平台工作狀態。

| 看到的現象 | 下一步 |
|---|---|
| 缺圖或路徑中出現 images/images | 確認傳入的是 workspace 根目錄，檢查 JSON 的相對路徑。 |
| leakage 或 duplicate id | 查訊息中的集合和影像。移除跨集合重複，修正集合內重複 ID，重新檢查。 |
| `next=train` 長時間沒變 | 請 Codex「查本次訓練的工作 ID、執行狀態和最後 50 行平台 log，先不要重新提交」。若使用 Docker 且已知容器名稱，可執行 `docker logs --tail 50 容器名稱`。 |
| `ERROR` | 找最後一個成功的 committed 與錯誤的 action。保留工作 ID、錯誤行和平台 log，再處理原因。 |
| 重連後不確定進度 | 請 Codex「從這次結果目錄的 deft_state.json 接續，先查原工作是否仍在跑，不要重複提交」。請勿手改狀態檔。 |
| 已更動標註 | 請建立新的結果目錄，保留原本的評估和模型。 |

### 在 Docker 上找出訓練 log

如果平台使用這套 Skill 隨附的 Docker 提交工具，在結果目錄執行以下指令。把 `iter1` 改為想看的輪次。尚未提交訓練時不會有 `train_submission.json`。

```bash
JOB_FILE=iter1/train/train_submission.json
if [ -f "$JOB_FILE" ]; then
  CONTAINER_ID=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["backend_ref"])' "$JOB_FILE")
  docker inspect --format '{{.State.Status}} {{.State.ExitCode}}' "$CONTAINER_ID"
  docker logs --tail 50 "$CONTAINER_ID"
fi
```

若狀態為 `running`，使用 `docker logs -f "$CONTAINER_ID"` 持續追蹤。若狀態為 `exited`，結束碼 0 表示程序正常退出，仍要核對 checkpoint 是否存在。非零時先查看錯誤行和前後文。已移除的容器無法再用 docker logs 查詢，請改讀工作保存的日誌。

## 5. 如何解讀 DEFT_REPORT.html

1. 從結果目錄取回 `DEFT_REPORT.html`，雙擊即可離線檢視。若顯示「尚無最終評估」，先看執行狀態與 log。
2. 看 Benchmark 的實測值與門檻。Normal Precision 是預測為 OK 的樣本中，實際為 OK 的比例。每類 Recall 是該真實類別中被正確分類的比例。留意分母，尤其是樣本少的類別。
3. 混淆矩陣以列表示真實類別，以欄表示模型答案。缺陷列落在 OK 欄代表漏檢。落在另一個缺陷欄代表錯分。INVALID 代表無法辨識答案。「—」代表無法計算。
4. 要追查某筆結果，可用錯誤 ID 搜尋對應的 JSON 和影像。請用 Proxy 的錯誤分析下一輪，保留 Benchmark 作獨立驗證。
