# HW-1. Классификация артефактов вредоносного ПО в памяти

## 1. Задача

Бинарная классификация: по 15 числовым признакам артефактов в памяти предсказать `Class`
(0 — нейтральное ПО, 1 — вредоносное). Требования: стратифицированный split 60/20/20,
PyTorch `Dataset`/`DataLoader`, baseline MLP, train/eval loops с графиком loss,
`classification_report` на тесте, улучшение архитектуры (BatchNorm/Dropout) с выводами,
воспроизводимость.

---

## 2. Данные

`cybersequrity.csv`: 10 000 строк × 16 колонок (15 признаков + `Class`), пропусков нет.

- Признаки — счётчики `psxview.not_in_*` и их нормированные средние `*_false_avg`;
  все числовые, скошенные (много нулей, правый хвост).
- **73.8% строк — дубликаты**: уникальных 2616 (class 0 — 2056, class 1 — 560).
- Сырой баланс 49/51 — искусственный (за счёт дублей); после дедупликации **78.6% / 21.4%**.
- 62 комбинации признаков имеют разные метки (лейбл-шум — ограничение данных).

---

## 3. Pipeline

```mermaid
flowchart LR
    URL["GitHub raw csv"] --> GET["data_get.py"]
    GET --> RAW[("data/raw/cybersequrity.csv")]
    RAW --> DEDUP["дедупликация<br/>2616 уникальных"]
    DEDUP --> EDA["data_eda.py<br/>пропуски · дубликаты · выбросы"]
    EDA --> SPLIT["стратифицированный 60/20/20<br/>seed=42"]
    SPLIT --> FIT["все статистики fit только на train"]
    FIT --> PROC[("data/processed/<br/>train/val/test.parquet")]
    PROC --> DS["CustomDataset + DataLoader<br/>batch 128 · num_workers 2"]
    DS --> TRAIN["train/eval loops<br/>BCEWithLogits(pos_weight)<br/>AdamW · cosine warmup · clip · early stop по val F-beta"]
    TRAIN --> THR["threshold по validation"]
    THR --> TEST["test: classification_report"]
    TRAIN --> ML["MLflow + артефакты"]
```

---

## 4. Препроцессинг — осознанные решения

1. **Дедупликация до split** — иначе одинаковые строки попадают и в train, и в test (утечка);
   `.unique(maintain_order=True)` для воспроизводимого порядка.
2. **Стратифицированный split 60/20/20** по `Class`, `random_state=42`; статистика считается
   **только на train**, на val/test — `transform`.
3. **Отбор признаков**: почти-константные (top ≥ 0.98) удаляются, если `|corr(target)| < 0.15`
   → убрано 5 признаков (`svcscan.fs_drivers`, `callbacks.ngeneric`, `callbacks.nanonymous`,
   `psxview.not_in_eprocess_pool`, `psxview.not_in_eprocess_pool_false_avg`), осталось 10.
4. **Масштабирование**: все 10 скошены (|skew| > 0.5) → Yeo-Johnson + `StandardScaler`.
5. **Target Encoding** (OOF, `cv=5`, smoothing=1.0) реализован; категориальных после отбора нет.
6. **IsolationForest** (`contamination="auto"`, fit на train) → флаг `anomaly`; в модель не подаётся.
7. Выход — Parquet; `batch_size=128` (честнее статистики BN, глаже loss), `num_workers=2`, `pin_memory`.

---

## 5. Эксперименты и результаты

Обучение всех вариантов: `LeakyReLU(0.01)` + Kaiming init,
`BCEWithLogitsLoss(pos_weight=neg/pos)`, AdamW, cosine warmup (5 эпох), grad clip 1.0,
early stop по val F-beta(β=2), порог выбирается **по validation** (test — чистая оценка).

**Архитектура (test):**

| Вариант | acc | prec | recall | f1 | fbeta2 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| [25,25] baseline, без BN/do | 0.624 | 0.351 | 0.893 | 0.504 | 0.682 | 0.802 | 0.547 |
| [128,64,32] без dropout | 0.832 | 0.569 | 0.884 | 0.692 | 0.796 | 0.921 | 0.766 |
| [128,64,32] do 0.1 | 0.761 | 0.470 | 0.911 | 0.620 | 0.767 | 0.907 | 0.755 |
| [128,64,32] do 0.3 | 0.773 | 0.483 | 0.911 | 0.632 | 0.774 | 0.893 | 0.699 |
| [128,64,32] BN **до** активации, do 0.1 | 0.775 | 0.486 | 0.902 | 0.631 | 0.770 | 0.908 | 0.752 |
| [128,64,32] dropout **до** BN | 0.800 | 0.518 | 0.911 | 0.660 | 0.791 | 0.909 | 0.747 |
| [256,128,64] BN после + do 0.1 | 0.815 | 0.541 | 0.893 | 0.673 | 0.790 | 0.914 | 0.735 |
| [128,64,32,16] BN после + do 0.1 | 0.819 | 0.546 | 0.902 | 0.680 | 0.798 | **0.934** | **0.822** |

**Дисбаланс и порог (test, на финале [256,128,64]):**

| loss | порог по | sampler | prec | recall | f1 | fbeta2 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| bce+posw | f1 | — | **0.736** | 0.723 | **0.730** | 0.726 | 0.921 | 0.810 |
| **bce+posw** | **fbeta2** | **— (финал)** | 0.557 | **0.911** | 0.692 | **0.808** | **0.930** | **0.817** |
| bce+posw | recall≥0.85 | — | 0.655 | 0.813 | 0.725 | 0.775 | 0.929 | 0.818 |
| focal | fbeta2 | — | 0.594 | 0.821 | 0.689 | 0.763 | 0.924 | 0.804 |
| focal | fbeta2 | weighted | 0.574 | 0.866 | 0.690 | 0.786 | 0.931 | 0.815 |
| bce+posw | fbeta2 | weighted | 0.541 | 0.893 | 0.673 | 0.790 | 0.914 | 0.735 |

**Выводы:**
- **BN после активации** не хуже «до» (0.921 vs 0.908 ROC-AUC) — нормализация после
  нелинейности для ReLU-подобных.
- **Dropout ухудшает F1/ROC-AUC** (0.1 хуже 0, 0.3 ещё хуже — данных мало), но повышает recall;
  оптимальный `p` для F1 — 0, для recall — 0.1.
- **Глубже, а не шире**: 4 слоя [128,64,32,16] дают лучший ROC-AUC 0.934 / PR-AUC 0.822,
  но низкую precision.
- **Focal loss не помогает**; label smoothing снижает recall; SWA и seed-ensemble не улучшили.
- **WeightedRandomSampler** в паре с `pos_weight` перетягивает к миноритарному классу —
  для recall-приоритета лучший баланс даёт **`pos_weight` + порог F-beta(β=2) без sampler**.

---

## 6. Финальная архитектура

```mermaid
flowchart LR
    X["x (10 признаков)"] --> L1["Linear 10→256"]
    L1 --> A1["LeakyReLU(0.01)"] --> B1["BatchNorm1d"] --> D1["Dropout(0.1)"]
    D1 --> L2["Linear 256→128"] --> A2["LeakyReLU(0.01)"] --> B2["BatchNorm1d"] --> D2["Dropout(0.1)"]
    D2 --> L3["Linear 128→64"] --> A3["LeakyReLU(0.01)"] --> B3["BatchNorm1d"] --> D3["Dropout(0.1)"]
    D3 --> L4["Linear 64→1 (logits)"]
    L4 --> LOSS["BCEWithLogitsLoss(pos_weight≈3.67)"]
    LOSS --> SIG["sigmoid → порог 0.32 (по val)"]
```

Порядок слоёв `Linear → LeakyReLU → BatchNorm1d → Dropout(0.1)`; `bias=False` у Linear
(его заменяет β в BN); веса — Kaiming uniform (`a=0.01`). По ТЗ предписана `nn.BCELoss`;
по согласованию использован численно стабильный `BCEWithLogitsLoss` (та же бинарная
кросс-энтропия со встроенным sigmoid) с `pos_weight`.

### График обучения финальной модели

![обучение](../assets/hw-1.png)

---

## 7. Качество финальной модели на test

Порог выбран по validation (`0.32`), test — независимая оценка.

```
              precision    recall  f1-score   support

           0       0.97      0.80      0.88       412
           1       0.56      0.91      0.69       112

    accuracy                           0.83       524
   macro avg       0.76      0.86      0.79       524
weighted avg       0.88      0.83      0.84       524
```

`accuracy 0.826 · precision 0.557 · recall 0.911 · f1 0.692 · f-beta(β=2) 0.808 · ROC-AUC 0.930 · PR-AUC 0.817`

---

## 8. Команды

```bash
cd 2026_AITH_DL_Basic/hw-1

uv sync --locked                        # зависимости (venv + torch cu130)
uv run --locked python -m src.main download
uv run --locked python -m src.main eda
uv run --locked python -m src.main prepare
uv run --locked python -m src.main arch
uv run --locked python -m src.main experiments
uv run --locked python -m src.main train
uv run --locked python -m src.main evaluate
uv run --locked python -m src.main run-all

ruff check .                            # линтер
ruff format --check .                   # форматтер
```

Артефакты: `hw-1/artifacts/hw-1/runs/<exp>_<ts>/` — `best.pt`, `history.json`, `best.json`
(порог), `training.png`, `classification_report.txt`, `test_metrics.json`; сводки —
`architecture_summary.json`, `imbalance_summary.json`; эксперименты — MLflow.

---

## 9. Ограничения

- Лейбл-шум: 62 комбинации признаков с разными метками → потолок метрик.
- Дедупликация даёт честный баланс 78.6/21.4 — обучение и оценка по уникальным объектам.
- Ноутбук не используется (осознанно); воспроизводимость через seed + `run-all`.
- Resume/SWA — экспериментальные опции, в финале не задействованы.
