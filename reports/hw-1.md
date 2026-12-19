# HW-1. Бинарная классификация

## 1. Задача

Задачу классификации вредоносного ПО `Class 0-1` можно рассмотреть как антифрод, поэтому приоритет отдаём `recall`.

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
    DS --> TRAIN["train/eval loops<br/>FocalLoss(γ=2, pos_weight) + weighted sampler<br/>AdamW · cosine warmup · clip · early stop по val F-beta"]
    TRAIN --> THR["порог и выбор конфига по validation"]
    THR --> TEST["test: classification_report"]
    TRAIN --> ML["MLflow + артефакты"]
```

---

## 4. Препроцессинг

1. Дедупликация до `split`, чтобы исключить утечку данных
2. Стратифицированный `split 60/20/20`
3. Статистика считается только на `train`
4. Убрано 5 почти константных признаков с `|corr| < 0.15`: `svcscan.fs_drivers`, `callbacks.ngeneric`, `callbacks.nanonymous`,
   `psxview.not_in_eprocess_pool`, `psxview.not_in_eprocess_pool_false_avg`
5. Числовые признаки преобразованы `Yeo-Johnson` и отмасштабированы `StandardScaler`
6. Реализован `Target Encoding` с `OOF` и сглаживанием для категориальных фичей, которых после отбора не осталось
7. Проведён поиск аномалий через `IsolationForest`, но объекты не отбрасываются
8. Подготовленные данные лежат в формате `parquet`

---

## 5. Эксперименты

- Данные `batch_size=128` и `num_workers=2`
- Активации `LeakyReLU(0.01)` + `Kaiming init`
- Лосс `FocalLoss(γ=2, pos_weight=neg/pos)` в финале (`BCEWithLogitsLoss` в части экспериментов)
- Оптимизатор `AdamW` + `cosine warmup` (на 5 эпох)
- Есть `grad clip = 1.0` и `early stop` по `val F-beta(β=2)`
- Конфигурация и порог выбираются по `validation`, `test` — однократная финальная оценка

**Сравнение архитектур на `validation`:**

| Вариант | acc | prec | recall | f1 | fbeta2 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| [25,25] baseline, без BN/dropout | 0.511 | 0.294 | 0.920 | 0.446 | 0.645 | 0.671 | 0.360 |
| [128,64,32] без dropout | 0.876 | 0.654 | 0.893 | 0.755 | 0.832 | 0.932 | 0.768 |
| [128,64,32] dropout 0.1 | 0.799 | 0.517 | 0.938 | 0.667 | 0.806 | 0.909 | 0.729 |
| [128,64,32] dropout 0.3 | 0.788 | 0.502 | 0.955 | 0.658 | 0.809 | 0.906 | 0.714 |
| [128,64,32] BN до активации, do 0.1 | 0.784 | 0.498 | 0.973 | 0.659 | 0.817 | 0.922 | 0.761 |
| [128,64,32] dropout до BN | 0.793 | 0.510 | 0.946 | 0.663 | 0.808 | 0.926 | 0.797 |
| [256,128,64] BN после + dropout 0.1 | 0.859 | 0.614 | 0.911 | 0.734 | 0.831 | 0.932 | 0.826 |
| [128,64,32,16] BN после + dropout 0.1 | 0.851 | 0.601 | 0.902 | 0.721 | 0.820 | 0.935 | 0.819 |

**Дисбаланс и порог на `validation` для [256,128,64]:**

| loss | порог по | sampler | prec | recall | f1 | fbeta2 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| bce+posw | f1 | — | **0.800** | 0.750 | **0.774** | 0.759 | 0.931 | 0.830 |
| bce+posw | fbeta2 | — | 0.614 | 0.911 | 0.734 | 0.831 | 0.932 | 0.826 |
| bce+posw | recall≥0.85 | — | 0.667 | 0.857 | 0.750 | 0.811 | 0.934 | 0.827 |
| focal | fbeta2 | — | 0.643 | 0.884 | 0.744 | 0.822 | 0.928 | 0.809 |
| focal | fbeta2 | weighted (финальный) | 0.599 | **0.920** | 0.725 | **0.831** | **0.939** | **0.839** |
| bce+posw | fbeta2 | weighted | 0.571 | 0.929 | 0.707 | 0.825 | 0.918 | 0.722 |

**Выводы:**
- `BN` даёт основной прирост, положение до/после активации в пределах шума
- `Dropout` на [128,64,32] ухудшает `F-beta/ROC-AUC`, но повышает `recall`
- 4 слоя [128,64,32,16] дают лучший `ROC-AUC = 0.935` (val), но уступают [256,128,64] по `F-beta`
- `Focal loss` сам по себе не улучшает, но `focal + weighted sampler` даёт лучший val `PR-AUC = 0.839` — выбран в финал
- `WeightedRandomSampler` вместе с `BCE+pos_weight` перетягивает к миноритарному классу и ухудшает `F-beta/PR-AUC`

---

## 6. Финальная архитектура

```mermaid
flowchart LR
    X["x (10 признаков)"] --> L1["Linear 10→256"]
    L1 --> A1["LeakyReLU(0.01)"] --> B1["BatchNorm1d"] --> D1["Dropout(0.1)"]
    D1 --> L2["Linear 256→128"] --> A2["LeakyReLU(0.01)"] --> B2["BatchNorm1d"] --> D2["Dropout(0.1)"]
    D2 --> L3["Linear 128→64"] --> A3["LeakyReLU(0.01)"] --> B3["BatchNorm1d"] --> D3["Dropout(0.1)"]
    D3 --> L4["Linear 64→1 (logits)"]
    L4 --> LOSS["FocalLoss(γ=2, pos_weight≈3.67)"]
    LOSS --> SIG["sigmoid → порог 0.54 (по val)"]
```

- Порядок слоёв `Linear → LeakyReLU → BatchNorm1d → Dropout(0.1)`; `bias=False`
- Веса `Kaiming uniform` (`a=0.01`)

### Кривые обучения финальной модели

![обучение](../assets/hw-1.png)

---

## 7. Качество финальной модели

Порог `0.54` выбран по `validation`, `test` — однократная оценка.

```
              precision    recall  f1-score   support

           0       0.96      0.83      0.89       412
           1       0.57      0.87      0.69       112

    accuracy                           0.83       524
   macro avg       0.77      0.85      0.79       524
weighted avg       0.88      0.83      0.84       524
```

`accuracy 0.834 / precision 0.574 / recall 0.866 / f1 0.690 / f-beta(β=2) 0.786 / ROC-AUC 0.931 / PR-AUC 0.815`

---

## 8. Артефакты

Эксперименты с моделями проводились в `MLflow`, артефакты после прогонов лежат в `./artifacts/hw-1/`
- `runs/<run>/best.pt`
- `runs/<run>/history.json`
- `runs/<run>/best.json`
- `runs/<run>/val_metrics.json`
- `runs/<run>/test_metrics.json`
- `runs/<run>/classification_report.txt`
- `runs/<run>/training.png`
- `architecture_summary.json`
- `imbalance_summary.json`
- `mlflow.db`

