# 多類別 DEFT 操作指南

適用於 `tao-run-deft-aoi-cosmos3-multiclass`。每筆輸入是一張 AOI 待測圖和一張 Golden 參考圖，模型回答正常或一個缺陷代碼。

> 適用環境　單機單張 NVIDIA GPU、Docker、Cosmos Framework 7.2 和 TAO Data Services 7.3。已完成訓練池內的小樣本驗收與 DeepPCB 正式比較。實際效能須用自己的獨立 Benchmark 判定。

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

若資料在子目錄，請把指令改為 `Run DEFT on ~/workspace/aoi.`，其中 `aoi` 直接包含 `annotations` 和 `images`。指定自己的候選池時，請把允許訓練的配對寫入該目錄的 `annotations/mining_pool.json`。新資料與新 KPI 使用新的結果目錄。

請核對選用的是 `tao-run-deft-aoi-cosmos3-multiclass`。確認畫面上的三組筆數、類別代碼、平台、GPU、最大輪數和 KPI。若想避免模型很少判為正常，可再要求 Normal Recall 至少 80%。上述數字僅供示範。

以本次小樣本驗收為例，啟動前摘要列出 35 筆 Mining、7 筆 Proxy、7 筆 Benchmark、7 類及跨組目標影像重疊 0。三份資料都只取自開發用訓練資料。請再確認模型、網路模式、候選池授權、各輪新增上限、是否共用起始模型及輸出目錄。請用自己的配額，並依風險排序 KPI。若要提高某類召回率，可以要求「以 NG BUBBLE 的 Recall 為主指標，目標 95%，並維持 Normal Precision 至少 98%」。

**請保留這次的結果目錄及工作 ID。** 看到檢查通過代表資料格式可用。看到平台工作 ID 且狀態為 running，才表示該工作已開始。起始工作通常是評估，訓練要等到選樣完成後才會出現。

## 3. 每一輪會產生什麼

以下路徑相對於本次結果目錄。第 1 輪為 `iter1`，第 2 輪為 `iter2`，依此類推。

| 階段 | 產物 | 怎麼判讀 |
|---|---|---|
| 初始化 | `deft_state.json`、`run.log`、`DEFT_REPORT.html` | 先確認本次目標與狀態。執行中的報告只是目前進度。 |
| 初始評估 | `baseline/proxy/predictions.json`、`metrics.json` | 基礎模型或共用起始 LoRA 的逐筆答案與指標。 |
| 選樣 | `iter1/mining/selected.json` | 本輪新增的待測圖、對應 Proxy 錯誤 ID、相似度與優先次序。 |
| 選樣證據 | `iter1/mining/similarity.json`、`mining_history_summary.json` | 前者將池中路徑連到錯誤 ID 與餘弦相似度，後者記錄去重。 |
| 組訓練集 | `iter1/assemble/train.json` | 本輪實際訓練清單，含先前保留的樣本。第二輪起累積數量通常大於本輪新增量。 |
| LoRA 訓練 | `iter1/train/` | 完成後檢查模型 checkpoint 和訓練設定。僅有空目錄無法證明訓練成功。 |
| 再評估 | `iter1/proxy/predictions.json`、`metrics.json` | 查看各類別變化、混淆矩陣和錯誤 ID，決定是否繼續。 |
| 最終驗證 | `benchmark/predictions.json`、`benchmark/metrics.json` | 使用選定模型。最好的模型可能是較早輪次或基礎模型。 |
| 完成 | `DEFT_REPORT.html` | 直接用瀏覽器開啟。先看 Benchmark 判定，再追溯各輪。 |

本次小樣本中，初始 Proxy 有 6 筆錯誤。SigLIP 從 35 筆候選中為每個錯誤找 5 個近鄰，去重後剩 15 筆。相似度至少 0.90 的有 4 筆，同類且可用的有 2 筆，所以第一輪使用 2 筆。沒有額外合成影像。這只是檔案核對範例。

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

### 核對實際訓練與評估

在上述結果目錄執行以下指令。若使用者只看到 `next=train`，先確認是否已有提交紀錄。

```bash
tail -n 3 iter1/train/status.json
find iter1/train -name config.yaml -o -name .metadata
find iter1/proxy -path '*/general/results.json'
```

- 小樣本使用 5 步驗收設定。最後一筆 `status.json` 顯示 `step=5`、`max_step=5` 和 `SUCCESS`，訓練日誌含 `image_grid_thw shape: torch.Size([2, 3])`。正式實驗請依啟動設定核對步數。
- 在 `iter1/train/deft_cr3_aoi/train/<run_name>/` 下查找 `config.yaml` 及 `checkpoints/iter_000000005/model/`。步數會隨工作變動。模型目錄應有 `.metadata` 和非空的 `.distcp` 權重檔。續訓與評估請使用 `iter_000000005` 這一層及配套的 Hydra 設定。
- 評估器會將影像對的 ID 存為 `video_id`。依 ID 核對 `response` 或原始 `full_response`，僅接受完整合法答案。缺、重複或多出的 ID 會阻止提交。明確無效答案保留在真實類別分母。請以 `metrics.json` 為準，原生畫面可能只顯示 `Accuracy: n/a`。
- 直接用 Docker 時可能出現 `TAO_API_JOB_ID` 狀態記錄警告。只有在容器結束碼為 0、結果檔完整且 ID 檢查通過時才可繼續。若遇到 `No module named 'cosmos_rl.policy'`，請確認使用更新後的多類別提交工具與相符的映像版本。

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

### 續跑時保留已完成的步驟

先讀 `run.log` 和 `deft_state.json`，查對應容器。仍在執行就繼續監看。若容器已成功而階段尚未登記，先核對原始檔與工作 ID，再請 Codex 接續登記。若容器失敗，保留日誌及失敗產物，修正後只重跑失敗階段。已提交選樣時沿用原本的 `assemble/train.json`。已完成 Benchmark 而報告遺失時，可請 Codex「從這次結果目錄重建報告，不要重新評估」。若比較多個方法，先鎖定全部選用模型，再讓每個不同模型各跑一次 Benchmark。

## 5. 如何解讀 DEFT_REPORT.html

1. 從結果目錄取回 `DEFT_REPORT.html`，雙擊即可離線檢視。若顯示「尚無最終評估」，先看執行狀態與 log。
2. 看 Benchmark 的實測值與門檻。Normal Precision 是預測為 OK 的樣本中，實際為 OK 的比例。每類 Recall 是該真實類別中被正確分類的比例。留意分母，尤其是樣本少的類別。
3. 混淆矩陣以列表示真實類別，以欄表示模型答案。缺陷列落在 OK 欄代表漏檢。落在另一個缺陷欄代表錯分。INVALID 代表無法辨識答案。「—」代表無法計算。
4. 要追查某筆結果，可用錯誤 ID 搜尋對應的 JSON 和影像。請用 Proxy 的錯誤分析下一輪，保留 Benchmark 作獨立驗證。

## 6. DeepPCB 三組比較範例

開啟結果根目錄的 `DEFT_REPORT.html`，或讀取同一目錄的 `comparison.csv`。這次比較使用相同的 165 對 Benchmark。每組的「訓練對數」是截至所選模型使用過的不同影像對數，「累計步數」包含沿用的起始訓練。ZS 的 0 代表沒有在本資料集微調。

| 方法 | 訓練對數 | 累計步數 | 模型來源 |
|---|---:|---:|---|
| ZS | 0 | 0 | 原始 Cosmos3 Nano，直接推論 |
| LoRA | 440 | 440 | 事先固定的起始 checkpoint，`seed/train/` 下的 `iter_000000440` |
| DEFT | 473 | 1848 | 由 LoRA 接續訓練，依 Proxy 選出第三輪，`targeted/iter3/train/` 下的 `iter_000000473` |

DEFT 三輪分別新增 26、3、4 對。每輪在累計清單訓練一遍，因此共更新 440 + 466 + 469 + 473 = 1,848 步。最後一個 checkpoint 名稱中的 473 只代表第三輪的更新步數。

**如何解讀差異**　DEFT 比 LoRA 多用了 33 對與 1,408 步。選樣、資料量與訓練步數都不同，因此無法把整體差異單獨歸因於選樣。每類缺陷只有 15 對，一筆就影響 6.67 個百分點。請同時看漏檢、各類錯分和 Normal Recall。

**核對來源**　先核對 `seed_lock.json` 指定的 LoRA 權重與 `locked.json` 的 DEFT 選模，再查 `zero/benchmark/`、`seed/benchmark/`、`targeted/benchmark/` 下的 `metrics.json` 和 `predictions.json`。每個不同的 checkpoint 僅做一次最終評估。若已有相同 checkpoint 與相同資料、設定的完整結果，直接重用。勿依 Benchmark 成績更換模型。
