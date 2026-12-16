# 2026_AITH_DL_Basic

Домашние работы по курсу глубокого обучения. Каждая `hw-N/` — самостоятельный uv-проект
со своим `.venv` и `uv.lock` (окружения не конфликтуют между собой).

## 1. HW-1

Задача бинарной классификации: предсказать `Class` (0 — нейтральное ПО, 1 — вредоносное)
по 15 числовым признакам артефактов в памяти.

- Commit: `837d6f1`
- Ветка: `hw-1`
- Run ID: `imb_01_20261217_012856`
- Recall: `0.911` · F1 `0.692` · ROC-AUC `0.930` · PR-AUC `0.817`
- Отчёт: [reports/hw-1.md](reports/hw-1.md)

## Установка и запуск (HW-1)

```bash
git clone https://github.com/CqurFar/2026_AITH_DL_Basic.git   # клонирование
cd 2026_AITH_DL_Basic/hw-1                                    # каталог проекта

uv sync --locked                                              # зависимости (venv + torch cu130)

uv run --locked python -m src.main download                   # загрузка датасета
uv run --locked python -m src.main eda                        # EDA
uv run --locked python -m src.main prepare                    # препроцессинг

uv run --locked python -m src.main arch                       # эксперименты: архитектура (BN/Dropout)
uv run --locked python -m src.main experiments                # эксперименты: дисбаланс/порог

uv run --locked python -m src.main train                      # обучение финальной модели
uv run --locked python -m src.main evaluate                   # оценка на test

uv run --locked python -m src.main run-all                    # весь пайплайн (prepare → train → evaluate)

ruff check .                                                  # линтер
ruff format --check .                                         # форматтер
```
