# Rocket Design & Flight Planning (~100M)

Специализированная генеративная модель с рассуждениями (`<think>`) и вшитыми детерминированными физическими слоями, обученная с нуля для проектирования ракет и планирования полёта на орбиту (окружение: физика **Kerbal Space Program**).

---

## Структура репозитория

```text
.
├── AGENTS.md                  # Инструкция для ИИ-агентов (порядок работы и инварианты)
├── README.md                  # Вы здесь
├── pyproject.toml             # Зависимости и настройки проекта
├── .gitignore                 # Игнор чекпоинтов, датасетов и кэшей
│
├── docs/                      # Вся архитектурная документация и спеки (7 этапов + справочник)
│   ├── 00_ARCHITECTURE_AND_OVERVIEW.md
│   ├── 01_STAGE_1_PRETRAIN.md
│   ├── 02_STAGE_2_MIDTRAIN.md
│   ├── 03_STAGE_3_LONG_CONTEXT.md
│   ├── 04_STAGE_4_FORMAT_FOLLOWING.md
│   ├── 05_STAGE_5_PREFERENCE_OPTIMIZATION_RFT_DPO.md
│   ├── 06_STAGE_6_REASONING.md
│   ├── 07_STAGE_7_RLVR_AND_DEMO.md
│   └── 08_PARTS_AND_CONSTANTS_REFERENCE.md
│
├── src/
│   ├── simulator/             # 3D-физика Кербина (kerbin_sim.py, constants.py, parts.py)
│   ├── data/                  # Top-Down сборщик ракет, sabotage, генераторы JSONL-датасетов
│   ├── model/                 # Токенизатор (BPE 8K) и 12-слойный трансформер (со слоями 5–6)
│   ├── train/                 # Скрипты обучения: Pretrain -> Midtrain -> SFT -> RFT/DPO -> Reasoning -> GRPO
│   └── demo/                  # Инференс, экспорт .craft и автопилот в KSP через kRPC
│
├── configs/                   # Конфиги гиперпараметров обучения
├── tests/                     # Тесты физики симулятора, замороженных слоёв и парсера
└── artifacts/                 # Локальные чекпоинты, обученный токенизатор, сгенерированные датасеты
    ├── checkpoints/
    ├── datasets/
    └── tokenizers/
```

---

## Быстрая навигация по спекам

* **Начать здесь:** [00_ARCHITECTURE_AND_OVERVIEW.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/00_ARCHITECTURE_AND_OVERVIEW.md) — вход/выход, архитектура 100M, слои 5–6.
* **Константы и детали:** [08_PARTS_AND_CONSTANTS_REFERENCE.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/08_PARTS_AND_CONSTANTS_REFERENCE.md) — единый источник правды по Кербину и ТТХ деталей.
* **Для агентов:** [AGENTS.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/AGENTS.md) — порядок разработки модулей и жёсткие ограничения.

---

## Статус этапов и чекпоинты (Google Drive)

Поскольку файлы весов (`.pt`) и шарды датасетов (`.bin` / `.jsonl`) исключены через `.gitignore` и не хранятся в GitHub, обученные чекпоинты выкладываются на Google Drive:

* **Этап 1 (Pretrain) — ✅ завершён (`val_loss = 3.8915`, `77.1M` параметров, `238` деталей KSP):**
  * Подробный отчёт, метрики и TODO перед Этапом 2: [docs/reports/STAGE_1_PRETRAIN_REPORT.md](docs/reports/STAGE_1_PRETRAIN_REPORT.md)
  * Чекпоинты (`stage1_model.pt`, `latest.pt`, графики, логи и SHA-256) на Google Drive: https://drive.google.com/drive/folders/1i6Rrrnfi93QeZv99NglGM_6GvxCJ9rST?usp=sharing *(распаковать в `artifacts/checkpoints/stage1_pretrain/`)*

---

## Быстрый старт (окружение)

```bash
# Создание виртуального окружения (через uv или venv)
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Проверка тестов
pytest
```

---

## Сборка претрейн-датасета и запуск в датацентре (GPU Docker)

### 1. Локальная сборка среднего корпуса (~100–150 МБ) и упаковка в `uint16` `.bin`
```bash
source .venv/bin/activate
python -m src.data.pretrain_dataset --mode medium --config configs/stage1_pretrain.yaml --no-tokenize
python -m src.model.tokenizer --config configs/stage1_pretrain.yaml
python -m src.data.pretrain_dataset --tokenize-only --config configs/stage1_pretrain.yaml
```

### 2. Сборка контейнера под Linux x86_64 GPU-ноды
Образ включает код модели (`RocketTransformer` с замороженными слоями 5–6), обученный токенизатор `ksp_tokenizer_8k.json` и пре-токенизированные шарды `pretrain_train.bin` / `pretrain_val.bin` (без необходимости доступа к интернету в датацентре):
```bash
# На Apple Silicon Mac обязательно указываем --platform linux/amd64 для серверных NVIDIA GPU
docker build --platform linux/amd64 -t rocket-pretrain:stage1 .
```

### 3. Запуск GPU-таски (1 GPU или Multi-GPU через `torchrun`)
```bash
# Автоматически определит число GPU (1 GPU -> python, >=2 GPU -> torchrun --nproc_per_node=N)
docker run --rm --gpus all \
  -v "$(pwd)/artifacts/checkpoints:/app/artifacts/checkpoints" \
  rocket-pretrain:stage1

# Переопределение параметров обучения (например, длинный прогон на кластере)
docker run --rm --gpus all \
  -v "$(pwd)/artifacts/checkpoints:/app/artifacts/checkpoints" \
  rocket-pretrain:stage1 --max-steps 5000 --batch-size 16 --grad-accum-steps 8

# Опциональная пересборка полного корпуса (~2-4 ГБ) прямо внутри GPU-контейнера
docker run --rm --gpus all \
  -e REBUILD_DATASET_MODE=full \
  -v "$(pwd)/artifacts/checkpoints:/app/artifacts/checkpoints" \
  rocket-pretrain:stage1
```
