# 2026_AITH_DL_Basic

## 1. HW-1

Задача бинарной классификации, предсказать `Class 0-1`: нейтральное / вредоносное ПО.

- Commit: `b7b1681`
- Ветка: `hw-1`
- Run ID: `improved_20261219_194625`
- Recall: `0.866` · F1 `0.690` · ROC-AUC `0.931` · PR-AUC `0.815`
- Отчёт: [reports/hw-1.md](reports/hw-1.md)

## Установка и запуск

```bash
git clone https://github.com/CqurFar/2026_AITH_DL_Basic.git   # клонирование
cd 2026_AITH_DL_Basic/hw-1                                    # каталог проекта

uv sync --locked                                              # зависимости (venv + torch cu130)

uv run --locked python -m src.main download                   # загрузка датасета
uv run --locked python -m src.main eda                        # EDA
uv run --locked python -m src.main prepare                    # препроцессинг

uv run --locked python -m src.main arch                       # эксперименты с архитектурой (слои, BN, Dropout)
uv run --locked python -m src.main experiments                # эксперименты с дисбалансом и порогом

uv run --locked python -m src.main train                      # обучение финальной модели
uv run --locked python -m src.main evaluate                   # оценка

uv run --locked python -m src.main run-all                    # весь пайплайн (prepare, train, eval)

ruff check .                                                  # линтер
ruff format --check .                                         # форматтер
```
