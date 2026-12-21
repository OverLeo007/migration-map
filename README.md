# Migration Map

Локальная карта обсуждений жизни в Таиланде по сообщениям Telegram и YouTube. Браузер открывает `Migration-Map.html` с диска. Все данные, шрифты, код, поисковые индексы и веса MiniLM находятся внутри файла.

**Готовый HTML содержит исходные сообщения.** Храните его вне Git. В репозиторий входят код и тесты. Для пересборки нужны закрытые данные и локальная модель.

## Где менять карту

- [Интерфейс](map-ui/src/main.tsx) показывает карту и сравнение месяцев. [Карточка темы](map-ui/src/Study.tsx) открывает сообщения и поиск.
- [Обработка записей](map-ui/src/offline.ts) применяет фильтры в браузере. [Поиск](map-ui/src/search.ts) использует TF-IDF, [MiniLM](map-ui/src/encoder.ts) или объединяет результаты обоих методов.
- [Сборщик HTML](src/migration_map/local/standalone.py) сверяет исходные сообщения с выгрузкой, проверяет деревья тем и упаковывает данные.
- [Код исследования](src/migration_map/) и [параметры эксперимента](experiments/migration_map.yaml) описывают расчёты. Для независимой оценки предусмотрен [протокол](docs/local_review.md).

## Как пересобрать HTML

Используйте Node.js 24 и среду Python с зависимостями из [requirements-map.txt](requirements-map.txt) и [requirements-map-study.txt](requirements-map-study.txt). Для браузерной проверки нужен Chrome. Рабочий каталог `map-work` содержит `private/raw`, `private/next`, `private/maps`, `private/input-state.json` и `models`. Сборщик использует готовые расчёты.

Выполните команды из корня репозитория. Если рабочий каталог находится в другом месте, укажите его путь в обоих аргументах `--work`.

```powershell
Set-Location map-ui
npm ci
npm run build
Set-Location ..
python -B -m src.migration_map.local.standalone --work ../map-work
python -B scripts/check_standalone.py --work ../map-work
```

Сборщик заменит файл `../Migration-Map.html` после записи всех блоков. [Проверка](scripts/check_standalone.py) открывает его без сети, сверяет доли и примеры, проверяет выбор оригинала и сравнивает выдачу с Python. Типовые проверки кода запускает команда `python -B -m pytest -q`.
