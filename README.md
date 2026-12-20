# Migration Research Stand

## Migration Map

[Open the demo / Открыть демо](https://overleo007.github.io/migration-map/) ·
[Карта исследования](https://overleo007.github.io/migration-map/research/) ·
[Как читать карту](docs/migration_map.md) · [Локальный анализ](docs/migration_map_research.md) ·
[Вклады, поиск и деревья тем](docs/local_study.md)

На карте исследования доступны месячные итоги Telegram и YouTube за май–ноябрь
2025 года. Вопросы внутри подтем, просмотр оригиналов и сравнение деревьев
работают в локальной версии с отдельным сервером. В репозитории есть
[код исследования](src/migration_map/local/) и [протокол проверки](docs/local_review.md).
Исходные сообщения, модели и заполненные листы хранятся на компьютере исследователя.

The static demo uses invented messages, topics and counts. No GPU or archive is required.
For a fresh build, check out `codex/migration-map-mvp` and follow the commands below.

В [интерактивной карте](docs/migration_map.md) можно выбрать месяц, площадку
и способ учёта повторов. Все данные демо вымышлены. Для сборки нужны Python
3.11+ и Node.js 24 с npm. При первой сборке npm скачивает зависимости.
В корне ветки `codex/migration-map-mvp` выполните команды

```bash
python scripts/build_map.py
python scripts/export_local_map.py --out ../Migration-Map.html
python -m http.server 8080 --bind 127.0.0.1 --directory map-ui/dist
```

Откройте [локальную карту](http://127.0.0.1:8080/migration-map/).
Выберите «Жильё», затем «Залог за жильё» и переключите площадку.
Для остановки сервера нажмите Ctrl+C. Файл `../Migration-Map.html` можно
открыть двойным щелчком без сети. Сохраняйте его вне Git.

Демо читает [вымышленный сценарий](examples/migration_map/prompts.csv).
После правки сценария соберите сайт в чистом каталоге. Версия видна внизу карты.
Для отдельного анализа исходный CSV содержит `datetime` с часовым поясом,
`author`, `group` и `comment`. Площадка задаётся в описании файла.
При добавлении данных повторите импорт и назначение по сохранённой модели,
сверьте общий расчёт, затем откройте новую локальную версию.
Знаменатель доли включает сообщения без темы. Доли описывают выгрузку,
по ним нельзя судить о числе мигрантов или уровне жизни.

## EN

### Project Scope

This repository provides a local research stand for migration-focused text analysis:

- baseline corpus pipeline for Telegram/YouTube CSV datasets;
- toponym and urban-space analysis;
- migration narrative and place-perception analysis;
- reproducible sampling for manual coding;
- local literature retrieval/summarization over `articles/`;
- scholarly article discovery via open APIs;
- registry-driven web workspace for controlled experiment runs.

The stand is designed for **evidence-first research workflows** and stores reproducibility artifacts (manifests, context/evidence packs, audit traces).

### Repository Layout

```text
migration/
├── config.yaml
├── run_pipeline.py
├── src/
│   ├── pipeline modules (preprocess, language, topics, metrics, export)
│   ├── agents/            # controlled experiment runtime and research agents
│   ├── webapp/            # local web research workspace
│   ├── literature/        # local RAG-style retrieval over articles/
│   └── discovery/         # scholarly article discovery (OA-only download policy)
├── experiments/registry.yaml
├── queries/
├── articles/
├── data/
├── docs/
└── tests/
```

### Requirements

- Python 3.11+ (3.11/3.12 recommended for stable NLP stack behavior)
- local CSV datasets in paths configured in `config.yaml`
- optional internet access for discovery providers (Crossref/OpenAlex/etc.)
- note: `DS/` is gitignored and intended for local/private dataset files

Install:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Quickstart

1) Run baseline pipeline:

```bash
python run_pipeline.py --config config.yaml
```

2) Start web workspace:

```bash
python -B -m src.webapp.app
```

Open `http://127.0.0.1:8765/`.

3) Run a registry experiment from CLI (example):

```bash
python -m src.agents.cli run-experiment --id toponym_research_workflow --params "{\"hypothesis\":\"Bangkok districts are overrepresented in adaptation-related posts\",\"dataset_scope\":\"all\",\"top_n_toponyms\":10,\"samples_per_toponym\":5,\"max_texts_per_toponym\":500,\"random_state\":42,\"report_language\":\"en\"}"
```

### Main Run Modes

- **Pipeline**: `python run_pipeline.py --config config.yaml`
- **Web workspace**: `python -B -m src.webapp.app`
- **Agent CLI**: `python -m src.agents.cli ...`
- **Literature CLI**: `python -m src.literature.cli ...`
- **Discovery CLI**: `python -m src.discovery.cli ...`

### Where Results Are Written

- Baseline pipeline: `data/output/`
- Discovery: `data/discovery/`
- Literature index: `data/literature_index/`
- Agent outputs: `data/agent_*/<agent_id>/` (fallback: `tmp_write_check/agent_*/<agent_id>/`)
- Experiment manifests: `tmp_write_check/agent_experiments/<experiment_id>/run_manifest.json`
- Web packets/comparisons (if writable): `data/output/web_*` (fallback: `tmp_write_check/web_*`)

### Reproducibility and Audit

- `config.yaml` stores baseline pipeline settings.
- `random_state` is used across pipeline/agents for deterministic sampling.
- Every registry run stores:
  - `run_manifest.json` (parameters + outputs);
  - `experiment_config.json` (resolved experiment parameters).
- Controlled agent runtime emits audit artifacts to `data/agent_audit/` (fallback: `tmp_write_check/agent_audit/`).

See full reproducibility checklist: [docs/reproducibility.md](docs/reproducibility.md).

### Constraints and Assumptions

- CSV inputs must include: `datetime,author,group,comment`.
- Discovery module is **OA-only** and does not bypass paywalls.
- Literature module is local retrieval/summarization support, not autonomous final review writing.
- Web workspace executes registry-defined experiments only (no arbitrary shell execution from UI).

### Documentation Map

- Documentation index: [docs/index.md](docs/index.md)
- Researcher runbook: [docs/researcher_runbook.md](docs/researcher_runbook.md)
- Web guide: [docs/web_guide.md](docs/web_guide.md)
- Discovery guide: [docs/discovery_guide.md](docs/discovery_guide.md)
- Literature guide: [docs/literature_guide.md](docs/literature_guide.md)

---

## RU

### Назначение проекта

Этот репозиторий — локальный исследовательский стенд для анализа миграционных текстов:

- базовый пайплайн корпуса Telegram/YouTube CSV;
- анализ топонимов и городского пространства;
- анализ миграционных нарративов и place perception;
- воспроизводимая выборка для ручного кодирования;
- локальный retrieval/summary по научным статьям из `articles/`;
- поиск научных публикаций через открытые API;
- web-интерфейс с запуском только реестровых экспериментов.

Стенд ориентирован на **evidence-first workflow** и сохраняет артефакты воспроизводимости (manifest, context/evidence pack, audit).

### Структура репозитория

```text
migration/
├── config.yaml
├── run_pipeline.py
├── src/
│   ├── модули пайплайна (preprocess, language, topics, metrics, export)
│   ├── agents/            # контролируемый runtime экспериментов и агенты
│   ├── webapp/            # локальный web workspace исследователя
│   ├── literature/        # локальный retrieval по articles/
│   └── discovery/         # поиск статей (скачивание только OA PDF)
├── experiments/registry.yaml
├── queries/
├── articles/
├── data/
├── docs/
└── tests/
```

### Требования

- Python 3.11+ (рекомендовано 3.11/3.12 для стабильной NLP-совместимости)
- локальные CSV-датасеты по путям из `config.yaml`
- опционально интернет для discovery-провайдеров (Crossref/OpenAlex и др.)
- папка `DS/` игнорируется git и предназначена для локальных/приватных датасетов

Установка:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Быстрый старт

1) Запустить базовый пайплайн:

```bash
python run_pipeline.py --config config.yaml
```

2) Запустить web workspace:

```bash
python -B -m src.webapp.app
```

Открыть `http://127.0.0.1:8765/`.

3) Запустить эксперимент из реестра через CLI (пример):

```bash
python -m src.agents.cli run-experiment --id toponym_research_workflow --params "{\"hypothesis\":\"Районы Бангкока чаще связаны с сообщениями об адаптации\",\"dataset_scope\":\"all\",\"top_n_toponyms\":10,\"samples_per_toponym\":5,\"max_texts_per_toponym\":500,\"random_state\":42,\"report_language\":\"ru\"}"
```

### Основные режимы запуска

- **Pipeline**: `python run_pipeline.py --config config.yaml`
- **Web workspace**: `python -B -m src.webapp.app`
- **Agent CLI**: `python -m src.agents.cli ...`
- **Literature CLI**: `python -m src.literature.cli ...`
- **Discovery CLI**: `python -m src.discovery.cli ...`

### Где смотреть результаты

- Базовый пайплайн: `data/output/`
- Discovery: `data/discovery/`
- Literature index: `data/literature_index/`
- Выходы агентов: `data/agent_*/<agent_id>/` (fallback: `tmp_write_check/agent_*/<agent_id>/`)
- Манифесты запусков: `tmp_write_check/agent_experiments/<experiment_id>/run_manifest.json`
- Web packet/comparison (если директория доступна на запись): `data/output/web_*` (fallback: `tmp_write_check/web_*`)

### Воспроизводимость и аудит

- `config.yaml` хранит параметры базового пайплайна.
- `random_state` используется для детерминированных выборок.
- Каждый запуск эксперимента сохраняет:
  - `run_manifest.json` (параметры + выходы);
  - `experiment_config.json` (резолв параметров эксперимента).
- Контролируемый agent runtime пишет audit в `data/agent_audit/` (fallback: `tmp_write_check/agent_audit/`).

Подробно: [docs/reproducibility.md](docs/reproducibility.md).

### Ограничения и допущения

- Входные CSV должны содержать: `datetime,author,group,comment`.
- Модуль discovery работает только с open-access логикой и не обходит paywall.
- Модуль literature — это локальный retrieval/summarization для поддержки обзора, а не автогенерация итогового review без проверки.
- Web UI запускает только эксперименты из реестра (без произвольных команд из интерфейса).

### Карта документации

- Индекс документации: [docs/index.md](docs/index.md)
- Runbook исследователя: [docs/researcher_runbook.md](docs/researcher_runbook.md)
- Гайд по web-интерфейсу: [docs/web_guide.md](docs/web_guide.md)
- Гайд по discovery: [docs/discovery_guide.md](docs/discovery_guide.md)
- Гайд по literature: [docs/literature_guide.md](docs/literature_guide.md)
