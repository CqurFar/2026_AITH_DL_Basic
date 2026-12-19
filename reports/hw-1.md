# HW-1. Бинарная классификация

## 1. Задача

Задачу классификации вредоносного ПО `Class 0-1` можно рассмотреть как антифрод, поэтому приоритет отдаём `recall`

---

## 2. Данные

- Датасет `cybersequrity.csv`, 10 000 строк, 15 фичей + таргет, пропусков нет
- Все числовые признаки с правым хвостом, некоторые почти константные
- 74% строк - дубликаты, уникальных 2616 (`class 0 - 2056`, `class 1 - 560`)
- После дедупликации баланс классов 78/22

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

## 4. Препроцессинг

1. Дедупликация до `split`, чтобы исключить утечку данных
2. Стратифицированный `split 60/20/20`
3. Cтатистики считается только на `train`
4. Убрано 5 константных признаков, которые шумят `svcscan.fs_drivers`, `callbacks.ngeneric`, `callbacks.nanonymous`,
   `psxview.not_in_eprocess_pool`, `psxview.not_in_eprocess_pool_false_avg`
5. Числовые признаки отмасштабированы через `StandardScaler` и выровнены по `Yeo-Johnson`
6. Реализован `Target Encoding` с `OOF` и сглаживаем для категориальных фичей, который после отбора нет
7. Проведен поиск аномалии через `IsolationForest`, но объекты не отбрасываются
8. Подготовленные данные лежат в формате `parquet`

---

## 5. Эксперименты

- Данные `batch_size=128` и `num_workers=2`
- Активации `LeakyReLU(0.01)` + `Kaiming init`
- Лосс `BCEWithLogitsLoss (pos_weight=neg/pos)`
- Оптимизатор `AdamW` + `cosine warmup` (на 5 эпох)
- Есть `grad clip = 1.0` и `early stop` по `val F-beta(β=2)`

**Сравнение архитектур на `test`:**

| Вариант | acc | prec | recall | f1 | fbeta2 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| [25,25] baseline, без BN/dropout | 0.624 | 0.351 | 0.893 | 0.504 | 0.682 | 0.802 | 0.547 |
| [128,64,32] без dropout | 0.832 | 0.569 | 0.884 | 0.692 | 0.796 | 0.921 | 0.766 |
| [128,64,32] dropout 0.1 | 0.761 | 0.470 | 0.911 | 0.620 | 0.767 | 0.907 | 0.755 |
| [128,64,32] dropout 0.3 | 0.773 | 0.483 | 0.911 | 0.632 | 0.774 | 0.893 | 0.699 |
| [128,64,32] BN до активации, do 0.1 | 0.775 | 0.486 | 0.902 | 0.631 | 0.770 | 0.908 | 0.752 |
| [128,64,32] dropout до BN | 0.800 | 0.518 | 0.911 | 0.660 | 0.791 | 0.909 | 0.747 |
| [256,128,64] BN после + dropout 0.1 | 0.815 | 0.541 | 0.893 | 0.673 | 0.790 | 0.914 | 0.735 |
| [128,64,32,16] BN после + dropout 0.1 | 0.819 | 0.546 | 0.902 | 0.680 | 0.798 | 0.934 | 0.822 |

**Дисбаланс и порог на `test` для [256,128,64]):**

| loss | порог по | sampler | prec | recall | f1 | fbeta2 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| bce+posw | f1 | — | **0.736** | 0.723 | **0.730** | 0.726 | 0.921 | 0.810 |
| bce+posw | fbeta2 | — (финальный) | 0.557 | 0.911 | 0.692 | 0.808 | 0.930 | 0.817 |
| bce+posw | recall≥0.85 | — | 0.655 | 0.813 | 0.725 | 0.775 | 0.929 | 0.818 |
| focal | fbeta2 | — | 0.594 | 0.821 | 0.689 | 0.763 | 0.924 | 0.804 |
| focal | fbeta2 | weighted | 0.574 | 0.866 | 0.690 | 0.786 | 0.931 | 0.815 |
| bce+posw | fbeta2 | weighted | 0.541 | 0.893 | 0.673 | 0.790 | 0.914 | 0.735 |

**Выводы:**
- `BN` после активации показывает себя не хуже, чем до неё
- `Dropout` ухудшает `F1/ROC-AUC`, но повышает `recall`
- 4 слоя [128,64,32,16] дают лучший `ROC-AUC = 0.934` и `PR-AUC = 0.822`, но низкий `precision`
- `Focal loss` не улучает качество, `label smoothing` снижает `recall`
- `WeightedRandomSampler` вместе с `pos_weight` перетягивает к миноритарному классу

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

- Порядок слоёв `Linear → LeakyReLU → BatchNorm1d → Dropout(0.1)`; `bias=False`
- Веса `Kaiming uniform` (`a=0.01`)

### Кривые обучения финальной модели

![обучение](../assets/hw-1.png)

---

## 7. Качество финальной модели

```
              precision    recall  f1-score   support

           0       0.97      0.80      0.88       412
           1       0.56      0.91      0.69       112

    accuracy                           0.83       524
   macro avg       0.76      0.86      0.79       524
weighted avg       0.88      0.83      0.84       524
```

`accuracy 0.826 / precision 0.557 / recall 0.911 / f1 0.692 / f-beta(β=2) 0.808 / ROC-AUC 0.930 / PR-AUC 0.817`

---

## 8. Артефакты

Эксперименты с моделями проводились в `MLflow`, артефакты после прогонов леждат в `./artifacts/hw-1/`
- `best.pt`
- `history.json`
- `best.json`
- `architecture_summary.json`
- `experiments_summary.json`
- `imbalance_summary.json`
- `final_summary.json`

