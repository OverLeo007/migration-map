# Локальный анализ обсуждений

The standalone demo requires no source files. This optional, local-only workflow
compares TF-IDF and MiniLM on the same stratified sample. All source rows,
models, labels and map snapshots stay outside the repository. Never run this
workflow on a public runner or use its output as the public site.

## Рабочие файлы

[Демо](migration_map.md) использует только вымышленные примеры. Анализ реальных
реплик выполняется отдельно, в закрытом каталоге за пределами Git. Работайте
с доверенными локальными файлами. Не открывайте чужие файлы `joblib`.
Для каждого проекта используйте собственный каталог и одного писателя.
Исходный процесс `src/pipeline.py` остаётся доступен без изменений.

В отдельном окружении Python 3.12 установите PyTorch под свою видеокарту
или CPU, затем зависимости анализа. Сохраните версии для повторного запуска.

```bash
python -m pip install -r requirements-map.txt
python -m pip freeze > ../requirements-map.lock.txt
python -I scripts/research_map.py --help
```

Разместите файлы [многоязычной MiniLM](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42)
в `../models/<revision>/`. Нужны ровно файлы из [списка SHA-256](../experiments/minilm-checksums.json)
с сохранением вложенных папок. Команда анализа читает локальные веса
`safetensors` и запрещает исполнение кода из модели. Для CPU укажите
`--device cpu` до имени этапа. Параметры, квоты и два начальных значения
хранятся в [конфигурации](../experiments/migration_map.yaml).

### Описание поставок

Для входного CSV в UTF-8 нужен заголовок `datetime,author,group,comment`
именно в этом порядке. Время задайте в ISO 8601 с явным смещением или
в виде `01.03.2026 10:00:00 UTC+07:00`. Для Telegram учитываются поля
в несколько строк. Для YouTube поддержаны две формы однострочного экспорта
исходного загрузчика. В метаданных укажите площадку независимо от имени файла.
Пути в `../inputs.json` считаются от каталога этого файла.

```json
{
  "inputs": [
    {"path":"in/chat.csv","source":"telegram","scope":"group-export","delivery":"snapshot"},
    {"path":"in/videos.csv","source":"youtube","scope":"video-export","delivery":"independent"}
  ]
}
```

По возможности укажите также `rows` и `sha256` распакованного файла для
независимой проверки. Одинаковое содержимое хранится один раз. В разных
файлах с `independent` кратности складываются. Для `snapshot` одной площадки
и области `scope` берётся максимум кратности каждого ключа. Если тип неизвестен,
используйте `unknown`. Сравнение обоих вариантов попадёт в `audit/unresolved-*.json`.
Команда остановится до обновления рабочей карты. Уточните тип и повторите импорт.

## Порядок эксперимента

Ниже приведены условные даты. Выберите полные месяцы по UTC и отложите
последний для проверки обновления. Перед отбором выборки сохраните месячные
веса всех записей после очистки. Укажите все CSV, относящиеся к набору.

```bash
python -I scripts/research_map.py --root ../study prepare --inputs ../inputs.json --months 2026-01 2026-02 2026-03 --cutoff 2026-03-01T00:00:00Z
python -I scripts/research_map.py --root ../study sample --cutoff 2026-03-01T00:00:00Z
python -I scripts/research_map.py --root ../study pilot
python -I scripts/research_map.py --root ../study tfidf
python -I scripts/research_map.py --root ../study minilm
python -I scripts/research_map.py --root ../study select
python -I scripts/research_map.py --root ../study evaluate
python -I scripts/research_map.py --root ../study review
```

1. `prepare` записывает партиции Parquet, первичную причину каждого отказа,
   контрольные суммы и балансы в `imports/`, `audit/` и `periods/`. DuckDB
   различает отсутствие записей и нулевое число принятых сообщений. Уже
   на этом шаге проверьте границы и дни наблюдения в `coverage.json`.
   Для зеркала фиксируется пара групп с наибольшим пересечением по времени,
   автору и исходному тексту. Это гипотеза. Её нужно проверить на своей выгрузке.
2. `sample` отбирает строки до границы с учётом площадки, группы и месяца.
   Копии одного нормализованного текста попадают в одну часть. Проверьте
   `samples/<id>/strata.json` и `experiment_config.json`. Для формирования
   пар нужны непустые части и достаточное число лексически близких текстов.
   Лист `review/annotation.csv` содержит фрагменты текстов и требует защиты.
3. `pilot` подбирает размер пакета на обучающих текстах. Два следующих запуска
   обучают KMeans отдельно для TF-IDF и MiniLM. Порог отказа определяется по
   расстояниям на настройке. Пустой вектор всегда даёт отказ.
4. `select` фиксирует число центров и метод до открытия теста. Критерий
   учитывает согласие двух разбиений по скорректированному индексу Рэнда
   на сообщениях с темой в обоих запусках и долю сообщений с темой.
   `evaluate` сохраняет результат в `experiments/<id>/test.json` и таблицу
   `methods.csv`. Повторный запуск использует готовый результат. Без
   независимой разметки нельзя оценить F1 или заявить о точности метода.
5. `review` подбирает примеры у центра и у границы каждой обученной группы.
   В `experiments/<id>/review.json` есть идентификатор модели и номера кластеров.
   Сохраните проверенные подписи в локальный `../topics.json`.

Каждый кластер должен входить ровно в одну область. В примере показан формат
для двух кластеров. Вместо `model-id` вставьте полный идентификатор модели,
перечислите все её кластеры с нуля. Для каждого укажите название и короткий
придуманный вопрос. В одном представлении помещается от одной до восьми тем.

```json
{
  "model": "model-id",
  "project_id": "example",
  "groups": [{
    "id": "home",
    "title": "Жильё",
    "topics": [
      [0, "Стоимость", "Сколько стоит месяц аренды?"],
      [1, "Условия", "Когда можно въехать в квартиру?"]
    ]
  }]
}
```

## Построение и обновление

```bash
python -I scripts/research_map.py --root ../study render --labels ../topics.json --months 2026-01 2026-02
python -I scripts/research_map.py --root ../study render --labels ../topics.json --previous-months 2026-01 2026-02 --months 2026-03 --check-union
```

Для новой поставки сначала добавьте файл к перечню прежних и повторите
`prepare` для всего периода. Используйте ту же границу. Запустите только
`render` с сохранённой моделью. Месяцы с пересечением надо посчитать по
новому составу из всех файлов, каждый месяц указать один раз. Для повторной
проверки выполните ту же команду ещё раз. Посмотрите счётчики новых строк в
`input-state.json` и использования кеша в `audit/render-*.json`.

Флаг `--check-union` запускает отдельный расчёт объединённого периода и
сверяет состав строк, назначения, отказы, координаты и все счётчики.
Сводки дополнительно проверяются запросом по исходным записям. Для просмотра
без активации добавьте `--no-activate`. Указатели `maps/<project_id>/current.json`
и `previous.json` хранят ссылки на последнюю и предыдущую проверенные карты.
При смене очистки, модели и структуры тем создайте новую версию. Сравнение
временных рядов требует повторного расчёта всех месяцев в одной версии.

Для показа без сети сначала [соберите интерфейс](../README.md#migration-map).
Подставьте путь к снимку, напечатанный командой `render`. Пример в PowerShell

```powershell
$map = Get-Content -Raw ../study/maps/example/current.json | ConvertFrom-Json
python -I scripts/export_local_map.py --snapshot "../study/$($map.path)" --out ../study/map.html
```

Полученный HTML содержит локальные агрегаты. Храните его вне сайта и Git.
Публичный сборщик не принимает снимки и проверяет каждый выпуск по
вымышленному сценарию. Все команды анализа выполняются локально.
Для тестов на вымышленных данных установите pytest и запустите
`python -m pytest -q tests/test_map_demo.py tests/test_map_ingest.py tests/test_map_research.py`.
