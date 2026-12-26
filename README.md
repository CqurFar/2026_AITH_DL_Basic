## Установка и запуск

```bash
git clone https://github.com/CqurFar/2026_AITH_DL_Basic.git   # клонирование
cd 2026_AITH_DL_Basic/hw-2                                    # каталог проекта

uv sync --locked                                              # зависимости (venv + torch cu130)

uv run --locked python main.py download                       # загрузка датасета
uv run --locked python main.py eda                            # EDA
uv run --locked python main.py prepare                        # препроцессинг

uv run --locked python main.py train                          # обучение финальной модели
uv run --locked python main.py evaluate                       # оценка

uv run --locked python main.py run-all                        # весь пайплайн (download, eda, prepare, train, evaluate)

ruff check .                                                  # линтер
ruff format --check .                                         # форматтер
```
