# ЛР1. Воспроизводимый проект: данные и пайплайн

**Вариант 2 — Wine Quality (UCI).** Регрессия: по 11 физико-химическим показателям
предсказать оценку качества красного вина (целое число 0–10).
В ЛР4 роль потока новых данных будут играть белые вина.

## Структура

```
src/            пакет с кодом: ingest, prepare, featurize, train, evaluate, utils
notebooks/      lr1_data_and_pipeline.ipynb — рабочий ноутбук для Colab
tests/          pytest: юнит-тесты и проверка воспроизводимости
data/raw/       исходный набор (под DVC, в Git только wine.csv.dvc)
data/processed/ data/features/   выходы этапов (под DVC через dvc.yaml)
models/         обученная модель (под DVC)
reports/        metrics.json и данные для графика (в Git)
params.yaml     все параметры пайплайна
dvc.yaml        описание этапов, dvc.lock — их зафиксированное состояние
pyproject.toml  зависимости, uv.lock — точные версии
```

## Развернуть окружение (Colab)

```bash
pip install -q uv
uv export --frozen --no-hashes --no-emit-project -o /content/requirements.lock.txt
pip install -q -r /content/requirements.lock.txt
```

Локально то же самое делает `uv sync`.

## Забрать данные и воспроизвести пайплайн

```bash
git clone https://github.com/St1ck123/mlopslr1.git && cd mlopslr1
dvc remote modify --local origin access_key_id <DAGSHUB_TOKEN>
dvc remote modify --local origin secret_access_key <DAGSHUB_TOKEN>
dvc pull
dvc repro          # Data and pipelines are up to date.
cat reports/metrics.json
```

Метрики лежат в `reports/metrics.json`, их также показывают `dvc metrics show`
и вкладка репозитория на DagsHub.

## Пайплайн

| Этап | Вход | Выход | Что делает |
|---|---|---|---|
| prepare | data/raw/wine.csv | data/processed/*.csv | проверка схемы, удаление дублей, разбиение 80/20 |
| featurize | data/processed/*.csv | data/features/*.csv | доля свободного SO₂, суммарная кислотность |
| train | data/features/train.csv | models/model.joblib | Ridge со стандартизацией (или RandomForest) |
| evaluate | модель и тест | reports/metrics.json | R², MAE, RMSE, проверка порога R² ≥ 0.25 |

```
  +-----------------------+
  | data/raw/wine.csv.dvc |
  +-----------------------+
              *
         +---------+
         | prepare |
         +---------+
              *
        +-----------+
        | featurize |
        +-----------+
         **        **
+-------+            *
| train |          **
+-------+        **
         **    **
        +----------+
        | evaluate |
        +----------+
```

Повторный `dvc repro` ничего не пересчитывает: DVC сравнивает хеши зависимостей
и значения параметров с записанными в `dvc.lock`.

Дубликаты (в красных винах их около 15 %) удаляются **до** разбиения: иначе одна и та
же строка попадает и в обучение, и в тест, и метрика завышается.

## Версии данных

Источник — полный файл `winequality-red.csv` в `data/external/` (вне Git и DVC,
`src.ingest` скачивает его с UCI). Версия данных — первые N строк файла:

| Тег | Команда | Строк | После удаления дублей | Тест, строк | R² | MAE | RMSE |
|---|---|---|---|---|---|---|---|
| `data-v1` | `python -m src.ingest` | 1000 | 851 | 171 | 0.3481 | 0.5695 | 0.7383 |
| `data-v2` | `python -m src.ingest --all` | 1599 | 1359 | 272 | 0.2672 | 0.5279 | 0.6959 |

Смена версии: `ingest --all` → `dvc add data/raw/wine.csv` → `dvc repro` →
`dvc push` → `git commit` → `git tag data-v2` → `git push`.

Возврат к прошлой версии:

```bash
git checkout data-v1
dvc checkout
dvc repro          # ничего не пересчитывает, metrics.json снова с R² = 0.3481
```

На v2 R² ниже, а MAE лучше: тестом становятся другие вина (хвост полного файла),
и разброс оценок в нём меньше (стандартное отклонение 0.81 против 0.92 на v1),
поэтому доля объяснённой дисперсии падает при меньшей абсолютной ошибке.

## Дополнительные задания

Обе вещи переключаются только в `params.yaml` (`data.split`, `train.model`),
код не меняется:

```bash
dvc exp run --temp -S data.split=random
dvc exp run --temp -S train.model=random_forest
dvc exp show
```

| Данные | Модель | ordered, R² | random, R² |
|---|---|---|---|
| v1 (1000) | Ridge | 0.3481 | 0.2663 |
| v1 (1000) | RandomForest 300/12/2 | 0.3415 | 0.2988 |
| v2 (1599) | Ridge | 0.2672 | 0.3329 |
| v2 (1599) | RandomForest 300/12/2 | 0.2932 | 0.3580 |

**Разбиение.** Даты в наборе нет, поэтому «по времени» здесь значит «по порядку
в файле»: тест — последние 20 % строк, как самые новые поступления. Утечки из
будущего, как в данных с датой, здесь нет, поэтому случайное разбиение не обязано
давать оценку выше. Разница в обе стороны (до 0.08) показывает, что хвост файла
по составу отличается от середины, а на тесте из 171–272 вин R² сильно зависит от
того, какие вина в него попали. Разбиение по порядку честнее: оно ближе к тому,
как модель будет работать на новой порции.

**Вторая модель.** RandomForest на v2 лучше Ridge при обоих разбиениях
(0.2932 против 0.2672), на v1 — примерно равен ему. Базовой оставлена Ridge как
более простая и быстрая.

**Воспроизводимость.** `tests/test_reproducibility.py` дважды запускает все
четыре этапа с нуля в чистых каталогах и сравнивает метрики с допуском 1e-9:

```bash
pytest -q          # 3 passed
```

## Проверки качества кода

Ruff (`ruff check`, `ruff format`) и pre-commit с хуками `ruff-check`,
`ruff-format`, `check-added-large-files` (1 МБ), `check-yaml`,
`detect-private-key`:

```bash
pre-commit install
pre-commit run --all-files
```

Токены в репозиторий не попадают: в Colab они читаются из «Секретов»
(`userdata.get`), ключи DVC пишутся только в `.dvc/config.local`.

## ЛР2. Эксперименты и реестр моделей

Проект продолжает Wine Quality (вариант 2). Эксперимент MLflow: `wine-quality-lr2`; модель: `wine-quality-regressor`.

Сервер: https://dagshub.com/St1ck123/mlopslr1.mlflow

В Colab задайте секрет `DAGSHUB_TOKEN`; не помещайте его в Git. Для трекинга нужны переменные `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`.

```bash
dvc pull
python -m src.experiments
python -m src.registry register
python -m src.registry promote
python -m src.registry status
python -m src.registry predict
```

Шесть запусков сравнивались на неизменном тесте; `train` и `evaluate` пишут данные в один MLflow run.

| № | Модель | R² | MAE | RMSE | Время, с |
|---|---|---:|---:|---:|---:|
| 1 | Ridge (alpha=1) | 0.2672 | 0.5279 | 0.6959 | 0.0204 |
| 2 | Ridge (alpha=10) | 0.2671 | 0.5277 | 0.6960 | 0.0050 |
| 3 | Random Forest (200/12/2) | 0.2901 | 0.5187 | 0.6849 | 1.2082 |
| 4 | Random Forest (300/16/1) | 0.2923 | 0.5180 | 0.6839 | 2.0972 |
| 5 | Gradient Boosting (200/2/2, lr=.05) | **0.3070** | **0.5139** | **0.6768** | 0.5395 |
| 6 | Gradient Boosting (350/3/2, lr=.05) | 0.2959 | 0.5264 | 0.6821 | 1.3063 |

Лучший запуск №5; его параметры сохранены в `params.yaml`. `champion` назначается только при улучшении R², а `challenger` остаётся кандидатом. Фактические номера версий следует читать через `python -m src.registry status`; они не содержатся в присланном ноутбуке.

Убедитесь, что `dvc repro -f` выполнен на лучших параметрах перед обновлением `dvc.lock`. Значения таблицы получены из выполненного Colab, а не из локального запуска GitHub-ветки.

# ЛР3. Тесты, валидация данных и непрерывная интеграция

Вариант 2 — Wine Quality (красные вина UCI). Схема `src/schema.py` проверяет
11 физико-химических признаков и целочисленную оценку `quality` от 0 до 10.
Валидация выполняется в самом начале `prepare`, до удаления дублей и разбиения.
Pandera собирает все нарушения (`lazy=True`) и печатает колонку, проверку,
значение и индекс строки. Для расчёта доли свободного SO₂ общий SO₂ должен быть
строго больше нуля. Диапазоны общие для таблицы и API.

| Группа | Проверки |
|---|---|
| Признаки и разбиение | Формулы SO₂ и кислотности, положение цели, отключение дополнительных признаков, сохранение порядка строк |
| Схема | Корректная строка, несколько ошибок сразу, дробная или отсутствующая оценка, неверный тип, пропуск и нулевой общий SO₂ |
| Пакетный прогноз | Порядок признаков модели, исключение цели, отказ при отсутствующем признаке, загрузка артефакта и CSV |
| FastAPI | `GET /health`, численный ответ `POST /predict`, ошибки 422 и 503; `TestClient` работает без сервера |
| Регрессии ЛР1–ЛР2 | Два независимых запуска пайплайна и обучение трёх типов регрессоров |

```bash
uv sync --locked --python 3.13
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

Для проверки API используется небольшая модель, которую фикстура обучает и
сохраняет во временном каталоге. Тест воспроизводимости требует исходный CSV и
запускается отдельно после `dvc pull` в задании `pipeline`.

```bash
uv run --locked dvc pull data/raw/wine.csv.dvc
uv run --locked dvc repro
uv run --locked dvc status --json
uv run --locked python -m src.predict --input data/raw/wine.csv
```

Пакетный прогноз сохраняет `reports/predictions.csv` в порядке входных строк.
Разрешено передать CSV без `quality`. При настроенном MLflow ключ
`--from-registry champion` выбирает модель ЛР2 по алиасу. HTTP-интерфейс
принимает JSON `{"records": [...]}` с 11 исходными признаками в каждом объекте.

### CI и сдача

Workflow `.github/workflows/ci.yml` разделён на `checks` и `pipeline`.
Первое задание ставит зависимости из `uv.lock` и запускает Ruff и pytest.
Второе скачивает версионированный вход из DagsHub, воспроизводит пайплайн,
требует пустой результат `dvc status --json`, отдельно запускает тест
воспроизводимости и публикует метрики в сводке и в комментарии к PR. Оно
использует Actions secret `DAGSHUB_TOKEN`. Кеш uv включён в обоих заданиях.

- [Успешный запуск CI](https://github.com/St1ck123/mlopslr1/actions/runs/48741313080):
  прошли `checks` и `pipeline`, `dvc status --json` вернул `{}`.
- [Комментарий GitHub Actions в PR №2](https://github.com/St1ck123/mlopslr1/pull/2#issuecomment-7614083821):
  R² = 0.3070, MAE = 0.5139, RMSE = 0.6768, 272 тестовых наблюдения.

**Опыт со сломанным тестом.** В коммите `6e4e15b` тест `test_health`
намеренно ожидал HTTP 201 вместо 200. В [красном запуске CI](https://github.com/St1ck123/mlopslr1/actions/runs/48739887061)
`checks` упал на `assert 200 == 201`, а `pipeline` был пропущен. PR получил
статус `BLOCKED`: [правило ветки `main`](https://github.com/St1ck123/mlopslr1/rules/29263300)
требует pull request и обе проверки. Коммит `d8ab517` вернул ожидание
HTTP 200, после чего тест снова прошёл.

![PR №2: успешная проверка и комментарий GitHub Actions с метриками](docs/lr3/pr-metrics.png)

## ЛР4. Выпуск, переобучение и мониторинг

Поток варианта 2 — белые вина UCI. `src.stream` детерминированно выделяет 20% уникальных наблюдений белых вин (seed 42) для фиксированного потока и сравнения версий. Остальные белые вина входят в обучающий набор при `--augment`.

```bash
uv sync --locked
uv pip install -r requirements-release.txt
uv run --no-sync python -m src.stream
uv run --no-sync python -m src.predict --input data/stream/white.csv --from-registry champion
uv pip install -r requirements-monitor.txt
uv run --no-sync python -m src.monitor --current data/stream/white.csv
```

[Отчёт Evidently](https://st1ck123.github.io/mlopslr1/) · [JSON](https://st1ck123.github.io/mlopslr1/drift.json) · [Дрейф цели](https://st1ck123.github.io/mlopslr1/target_drift.html).

`monitor.yml` (понедельник, 03:41 UTC) публикует HTML и JSON, при доле дрейфующих признаков > 30% или R² < 0,25 создаёт Issue с причиной и ссылками. `retrain.yml` (понедельник, 02:23 UTC) добавляет новые наблюдения, выполняет DVC, регистрирует challenger, сравнивает его с champion на одной и той же отложенной порции, продвигает только при росте R² и записывает DVC-версию в ветку с PR (main защищена проверками ЛР3). `predict.yml` по кнопке сохраняет файл прогнозов в артефакт. Расписание работает в ветке по умолчанию и отключается после 60 дней без активности в публичном репозитории.

Ограничения: дрейф распределений не гарантирует деградацию предсказаний; оценка R² требует меток; проверка агрегатного R² не контролирует подгруппы и возможные последствия ошибок. Повторное использование фиксированного набора для выбора моделей может привести к переобучению на него, поэтому для независимой оценки требуется отдельный контрольный набор.

### Фактические результаты ЛР4

Исходный champion v1; 793 белых вина в фиксированном потоке, 3168 белых вин в резерве обучения. [Прогноз](https://github.com/St1ck123/mlopslr1/actions/runs/50251923410), [мониторинг](https://github.com/St1ck123/mlopslr1/actions/runs/50252102438), [переобучение](https://github.com/St1ck123/mlopslr1/actions/runs/50252313521).

| Показатель | Тест красных вин | Поток белых вин |
|---|---:|---:|
| R² | 0.3070 | 0.1590 |
| MAE | 0.5139 | 0.6263 |
| RMSE | 0.6768 | 0.8025 |
| Дрейф признаков | — | 13 из 13 (100%) |

Оба порога нарушены, автоматически создан [Issue #5](https://github.com/St1ck123/mlopslr1/issues/5).

![Автоматический Issue #5](docs/lr4/issue.png)

Переобучение добавило 3168 белых вин к красным; DVC записал обновлённый набор, модель зарегистрирована как challenger v3. На одной отложенной порции R² v1 = 0.1590, v3 = 0.3435, MAE соответственно 0.6263 и 0.5626. Алиас champion автоматически переставлен на v3. [Сводка мониторинга](docs/lr4/initial-drift.json), [сравнение моделей](docs/lr4/promotion.json), [реестр](docs/lr4/registry_status.json).

Обновление DVC-версии оформлено [PR №6](https://github.com/St1ck123/mlopslr1/pull/6). GitHub требует подтверждения запуска CI для PR, созданного токеном Actions, поэтому перед слиянием проверки должны быть разрешены владельцем репозитория.
