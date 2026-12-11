"""Build the LR3 report from the LR2 DOCX template."""
from pathlib import Path
from shutil import copyfile

from docx import Document
from docx.shared import Cm, Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path.home() / "Downloads" / "Емельянов_23ИВ1б_Отчёт_ЛР2_MLOps.docx"
OUTPUT = ROOT / "Емельянов_23ИВ1б_Отчёт_ЛР3_MLOps.docx"
IMAGE = ROOT / "docs/lr3/pr-metrics.png"

doc = Document(TEMPLATE)
# Keep the cover page and its formatting from LR2; replace only the title lines.
doc.paragraphs[13].runs[0].text = "Отчет по лабораторной работе N 3"
doc.paragraphs[14].runs[0].text = '"Тесты, валидация данных и CI"'

# Remove the LR2 body while preserving the existing title page and section styles.
body = doc._element.body
for child in list(body):
    if child.tag.endswith("}sectPr"):
        continue
    paragraphs = child.findall(".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
    if any("Отчет по лабораторной работе N 3" in (node.text or "") for node in paragraphs):
        continue
    if any('"Тесты, валидация данных и CI"' in (node.text or "") for node in paragraphs):
        continue
    # Paragraphs before the first body heading belong to the cover.
    text = "".join(node.text or "" for node in paragraphs)
    if text and text[0].isdigit() and "Цель и исходные данные" in text:
        body_started = True
        body.remove(child)
        continue
    if globals().get("body_started"):
        body.remove(child)


def heading(text: str) -> None:
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(14)


def para(text: str) -> None:
    p = doc.add_paragraph(style="Normal")
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.add_run(text)


def table(headers: list[str], rows: list[list[str]]) -> None:
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    for cell, value in zip(t.rows[0].cells, headers):
        cell.text = value
        for run in cell.paragraphs[0].runs:
            run.bold = True
    for row in rows:
        cells = t.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = value

heading("1 Цель и исходные данные")
para("Цель работы — обеспечить автоматическую проверку проекта Wine Quality: валидировать входные данные, проверять подготовку признаков и прогноз, а также запускать lint, тесты и DVC-пайплайн в GitHub Actions. Работа продолжает репозиторий предыдущих лабораторных работ, вариант 2 — качество красного вина UCI.")
heading("2 Схема и проверка исходных данных")
para("В src/schema.py средствами Pandera описаны 11 физико-химических признаков и целевая оценка quality. Для каждого столбца заданы числовой тип, диапазон и запрет пропусков; quality должна быть целым числом от 0 до 10. Проверка с lazy=True выполняется в начале prepare до удаления дубликатов и разбиения. При ошибке печатаются столбец, условие, значение и индекс строки.")
para("Проверка на двух намеренно испорченных строках остановила prepare до записи обработанных данных:")
table(["Столбец", "Проверка", "Значение", "Индекс"], [["ph", "in_range(0, 14)", "42.0", "0"], ["quality", "in_range(0, 10)", "-1.0", "1"]])
heading("3 Тесты, прогнозирование и API")
para("Набор тестов разбит на проверки подготовки признаков и разбиения, схемы данных, пакетного прогноза и FastAPI. Проверяются несколько ошибок схемы одновременно, типы и пропуски, отсутствие утечки целевой переменной, порядок признаков модели, пакетное чтение CSV, а также ответы API. Для HTTP применяется FastAPI TestClient без запуска сервера; некорректная запись возвращает 422, недоступная модель — 503. Дополнительно проверяется повторяемость полного пайплайна на исходном CSV.")
para("Локальный запуск: Ruff check и format прошли; pytest — 24 passed, 1 skipped (предупреждение Starlette о httpx). dvc status --json вернул {}. На исходных данных: 1599 строк до очистки, 1359 после удаления дублей; обучающая и тестовая части — 1087 и 272 строки.")
heading("4 Непрерывная интеграция")
para("В .github/workflows/ci.yml настроены два задания. checks устанавливает окружение строго по uv.lock и выполняет Ruff и pytest. pipeline загружает версионированный набор из DagsHub с Actions secret DAGSHUB_TOKEN, воспроизводит DVC, проверяет чистый статус, повторяемость и публикует метрики в сводку и комментарий к PR. Включён кеш uv.")
para("Успешный запуск GitHub Actions #48741313080 завершил оба задания. Получены R² = 0.3070, MAE = 0.5139, RMSE = 0.6768 на 272 наблюдениях тестовой выборки.")
heading("5 Проверка блокировки слияния")
para("Для проверки защиты в коммите 6e4e15b в тесте /health ожидался статус 201 вместо фактического 200. CI завершился ошибкой: 1 failed, 22 passed, 1 skipped; PR получил BLOCKED. Правило ветки main требует pull request и успешные проверки checks и pipeline. В коммите d8ab517 ожидание восстановлено до 200, тест прошёл. На последнем коммите оба задания CI зелёные.")
para("Снимок pull request с комментарием CI и метриками:")
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(str(IMAGE), width=Inches(5.7))
caption = doc.add_paragraph("Рисунок 1 — Успешная проверка и комментарий с метриками в PR №2")
caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
heading("6 Итог")
para("Реализованы схема Pandera и ранняя проверка входа, групповые тесты, пакетный прогноз, API FastAPI и непрерывная интеграция. Намеренно сломанный тест подтвердил, что правило main блокирует слияние при красной проверке; после исправления проверки CI успешны. Pull request ЛР3 открыт в main; PR ЛР2 также остаётся открытым.")
para("Ссылки: PR №2 — https://github.com/St1ck123/mlopslr1/pull/2; успешный CI — https://github.com/St1ck123/mlopslr1/actions/runs/48741313080; красный CI — https://github.com/St1ck123/mlopslr1/actions/runs/48739887061.")

doc.save(OUTPUT)
print(OUTPUT)
