# Rocket Design & Flight Planning (~100M)

Специализированная генеративная модель с рассуждениями (`<think>`) и вшитыми детерминированными физическими слоями, обученная с нуля для проектирования ракет и планирования полёта на орбиту (окружение: физика **Kerbal Space Program**).

---

## Структура репозитория

```text
.
├── .agents/skills/            # Воркфлоу-скилы для агентов (физика 752..767, датасеты, симулятор, Colab, доки/решения)
├── AGENTS.md                  # Инструкция для ИИ-агентов (порядок работы и инварианты)
├── README.md                  # Вы здесь
├── pyproject.toml             # Зависимости и настройки проекта
├── .gitignore                 # Игнор чекпоинтов, датасетов и кэшей
│
├── docs/                      # Вся архитектурная документация, спеки и отчёты
│   ├── 00_ARCHITECTURE_AND_OVERVIEW.md
│   ├── 01_STAGE_1_PRETRAIN.md
│   ├── 02_STAGE_2_MIDTRAIN.md
│   ├── 03_STAGE_3_LONG_CONTEXT.md
│   ├── 04_STAGE_4_FORMAT_FOLLOWING.md
│   ├── 05_STAGE_5_PREFERENCE_OPTIMIZATION_RFT_DPO.md
│   ├── 06_STAGE_6_REASONING.md
│   ├── 07_STAGE_7_RLVR_AND_DEMO.md
│   ├── 08_PARTS_AND_CONSTANTS_REFERENCE.md
│   ├── 09_SIMULATOR_DESIGN_DECISIONS.md
│   ├── 10_SIMULATOR_GUIDE.md
│   └── reports/               # Отчёты этапов (Stage 1, Stage 2, переход симулятора на 238 деталей)
│
├── src/
│   ├── simulator/             # 3D-физика Кербина (kerbin_sim.py, constants.py, parts.py)
│   ├── data/                  # Подготовка датасетов (pretrain_dataset.py, midtrain_dataset.py и др.)
│   ├── model/                 # Токенизатор (BPE 8K) и 12-слойный трансформер (со слоями 5–6)
│   ├── train/                 # Скрипты обучения (pretrain.py, midtrain.py -> дальше Stages 3–7)
│   ├── eval/                  # Офлайн-эвалы и абляционные проверки (midtrain_eval.py)
│   └── demo/                  # Инференс, экспорт .craft и автопилот в KSP через kRPC
│
├── configs/                   # Конфиги гиперпараметров обучения (stage1_pretrain.yaml, stage2_midtrain.yaml)
├── notebooks/                 # Colab-ноутбуки для GPU-обучения (stage1_pretrain_colab.ipynb, stage2_midtrain_colab.ipynb)
├── scripts/                   # CLI-раннеры Colab и вспомогательные скрипты (colab_run_stage1.py, colab_run_stage2.py)
├── tests/                     # Юнит- и интеграционные тесты (физика, этажи 5–6, датасеты, эвалы)
└── artifacts/                 # Локальные чекпоинты, обученный токенизатор, сгенерированные датасеты
    ├── checkpoints/
    ├── datasets/
    └── tokenizers/
```

---

## Быстрая навигация по спекам

* **Начать здесь:** [00_ARCHITECTURE_AND_OVERVIEW.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/00_ARCHITECTURE_AND_OVERVIEW.md) — вход/выход, архитектура 100M, слои 5–6.
* **Текущее состояние модели (после Этапа 2):** [docs/reports/STAGE_2_MIDTRAIN_REPORT.md](docs/reports/STAGE_2_MIDTRAIN_REPORT.md) — актуальный статус, привязка к калькулятору и вход в Этап 3.
* **Константы и детали:** [08_PARTS_AND_CONSTANTS_REFERENCE.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/08_PARTS_AND_CONSTANTS_REFERENCE.md) — единый источник правды по Кербину и ТТХ деталей.
* **Для агентов:** [AGENTS.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/AGENTS.md) — порядок разработки модулей и жёсткие ограничения.
* **Симулятор за 2 минуты:** [10_SIMULATOR_GUIDE.md](docs/10_SIMULATOR_GUIDE.md) — модули, контракты, фазы полёта, физика, правила сборки, ошибки и награда, сверка с игрой. Почему он устроен так: [09_SIMULATOR_DESIGN_DECISIONS.md](docs/09_SIMULATOR_DESIGN_DECISIONS.md). Ход текущих работ: [reports/SIMULATOR_238_PROGRESS.md](docs/reports/SIMULATOR_238_PROGRESS.md).

---

## Статус этапов и чекпоинты

Поскольку файлы весов (`.pt`) и шарды датасетов (`.bin` / `.jsonl`) исключены через `.gitignore` и не хранятся в GitHub, тяжёлые артефакты распространяются через Google Drive либо хранятся локально в `artifacts/`:

* **Этап 1 (Pretrain) — ✅ завершён (`val_loss = 3.8915`, `77.1M` параметров, `238` деталей KSP):**
  * Подробный отчёт, метрики и инварианты: [docs/reports/STAGE_1_PRETRAIN_REPORT.md](docs/reports/STAGE_1_PRETRAIN_REPORT.md)
  * Чекпоинты (`stage1_model.pt`, `latest.pt`, графики, логи и SHA-256) на Google Drive: https://drive.google.com/drive/folders/1i6Rrrnfi93QeZv99NglGM_6GvxCJ9rST?usp=sharing *(распаковать в `artifacts/checkpoints/stage1_pretrain/`)*
* **Этап 2 (Midtrain) — ✅ завершён (`midtrain_val_loss = 0.3854`, `replay_val_loss = 3.6055`, `parse_rate = 100%`, `904` шага на `NVIDIA L4`):**
  * Подробный отчёт (архитектурные решения, фикс Этажа 5 `SYM_X3+`, абляция `759..767`, анализ `RMSNorm`, карта файлов): [docs/reports/STAGE_2_MIDTRAIN_REPORT.md](docs/reports/STAGE_2_MIDTRAIN_REPORT.md)
  * Основные метрики holdout-эвала (`250` ступеней) + абляции: `TWR_asl` MAE `0.0985` / `65.2%` exact (vs `2.8001` при обнулении `759..767` — **28×** деградация), `dV_vac` MAE `131.7 м/с` (vs `2222.4 м/с` — **17×** деградация), `G_max` MAE `0.2117` (vs `7.0236` — **33×** деградация), `propulsion_exact = 87.5%` (`7/8`).
  * Чекпоинт и отчёты находятся локально в `artifacts/checkpoints/stage2_midtrain/stage2_model.pt` (`USE_GDRIVE=0` в автоматическом прогоне; на Google Drive ещё не загружен).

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

## 3D-симулятор Кербина `kerbin_sim` (этап А)

Чистый Python (без numpy), детерминированный, ~40–50 мс на полный полёт до орбиты, все 238 деталей каталога. Быстрый гайд — [docs/10](docs/10_SIMULATOR_GUIDE.md), физика и все параметры — [docs/08, раздел 4](docs/08_PARTS_AND_CONSTANTS_REFERENCE.md).

```python
from simulator import simulate_mission, format_flight_log, launch_azimuth_for_inclination

mission = {"payload": {"mass_t": 1.2}, "milestones": [{"type": "ORBIT", "body": "KERBIN", "alt_km": 85, "inc_deg": 10}],
           "constraints": {"max_budget": 12000, "max_start_mass_t": 24.0}}
rocket = {"stages_top_down": [
    {"stage": 2, "parts": ["PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"]},
    {"stage": 1, "parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]},
]}
plan = {"launch_azimuth_deg": launch_azimuth_for_inclination(10),  # 80° — инерциальный азимут
        "gravity_turn_start_m": 1000, "initial_pitch_deg": 16, "max_q_throttle_pct": 75,
        "milestone_burns": [{"milestone_idx": 0, "trigger": "AT_APOAPSIS", "attitude": "PROGRADE",
                             "action": "CIRCULARIZE", "target_pe_km": 85}]}

result = simulate_mission(mission, rocket, plan)
print(result.success, result.error_code, result.orbit)  # True None OrbitalElements(... ~84.5x84.7 km, inc 10.0°)
print(format_flight_log(result))                       # event-driven лог для этапа Long Context
```

### Калибровка по настоящей игре (KSP 1.12.5)

* `python scripts/ksp_calibration/extract_ksp_parts.py ["путь/к/KSP"]` — сверяет все 238 деталей каталога (массы, топливо, двигатели, drag-кубы и кожухи, длины, узлы, маховики, перья, `radial_mount`), кривые сопротивления и подъёмной силы `Physics.cfg` с установленной игрой (только чтение; без аргумента сам находит KSP); все разделы должны быть `OK`. Каталог пересобирается `python scripts/extract_ksp_parts.py`.
* `python scripts/ksp_calibration/krpc_calibrate.py atmosphere|aero|fly` — точечные замеры через kRPC 0.8: атмосфера Кербина; сила сопротивления KSP (`simulate_aerodynamic_force_at`) по сетке высота × Mach × угол атаки для ракеты `KSPSIM_REF` на стартовом столе; лог реального полёта. `lift` — подъёмная сила и сопротивление по сетке угол атаки × Mach для ракет флота (по этим данным построена модель подъёмной силы, docs/08 раздел 4.8); `climate` — температура воздуха над KSC за целые игровые сутки и кривая давления (после неё `python scripts/ksp_calibration/build_air_tables.py` пересобирает `src/simulator/ksp_air.py`). Результаты пишутся в `artifacts/calibration/`.
* `python scripts/ksp_calibration/game_vs_sim.py run --program orbit|vertical --repeats 2` — летит одной и той же программой управления (тангаж, курс, газ по времени) в игре и в симуляторе и сравнивает траектории; автопилот kRPC подправляется медленной внешней петлёй (держит ~0.5° ниже команды без неё; `--no-trim` отключает), время суток старта передаётся в симулятор. `compare FILE --resim` пересчитывает сохранённый прогон текущей физикой без игры. Нужны мод kRPC в `GameData` и `pip install -e ".[ksp]"`.
* `python scripts/ksp_calibration/make_test_crafts.py --save <песочница>` — собирает испытательный флот (`scripts/ksp_calibration/test_fleet.py`) в настоящие `.craft` (экспорт `src/demo/craft_export.py`) и кладёт их в VAB сейва: эталон, выходящий на орбиту, и ракеты, которые должны разбиться разными способами (без перьев, два пера, жёсткий кивок, SRB-ускорители (проходят Max-Q ~58 кПа на перьях), слабый TWR, нехватка `dV`, двигатель без gimbal). Затем `python scripts/ksp_calibration/krpc_calibrate.py fleet` запускает каждую в игре автопилотом симулятора и сравнивает исход с предсказанием `kerbin_sim`. Зоопарк деталей (`ZOO`, `ZOO_EXPANDED`: вместе все семейства 238-детального каталога) проверяется на столе командой `krpc_calibrate.py zoo` (масса, детали, стейджинг, аэродинамика против симулятора) и летает через `fleet --only KSPZOO_...`.

`SimResult` содержит `status` (`ORBIT` / `ORBIT_MISMATCH` / `FAILED` / `INVALID`), первый код ошибки `error_code`, все нарушения `violations`, итоговую орбиту, пиковую перегрузку `max_g` (только замер: предела перегрузки, как и в KSP, нет), `max_q`, стоимость, стартовую массу, остаток `dV`, события и телеметрию. Тесты: `pytest tests/test_kerbin_sim.py`.

### Запуск на кластере без игры (`simulator.batch`)

Симулятору не нужны ни KSP, ни сторонние пакеты: все данные игры (drag-кубы, кривые `Physics.cfg`, каталог) уже лежат в `src/simulator`. Достаточно Python ≥ 3.10 и папки `src` (она уже есть в Docker-образе). Скорость: ~55 мс на полёт до орбиты в одном потоке, ~190 полётов/с на 16 ядрах.

```bash
# JSONL -> JSONL на всех ядрах ноды (число процессов: --workers, KERBIN_SIM_WORKERS или выделенные задаче CPU)
PYTHONPATH=src python -m simulator.batch run answers.jsonl results.jsonl
PYTHONPATH=src python -m simulator.batch run answers.jsonl results.jsonl --telemetry  # + события и телеметрия
PYTHONPATH=src python -m simulator.batch validate missions.jsonl                       # проверить миссии до обучения
```

Входная строка: `{"id": ..., "mission": {...}, "completion": "<think>...</think><rocket>...</rocket><flight_plan>...</flight_plan>"}` или вместо `completion` готовые объекты `"rocket"` + `"flight_plan"`. В выходной строке: `verdict` (`ORBIT` или код `ERR_*`), `reward`, орбита, `max_g`, `max_q_pa`, стоимость, масса, `launch_twr`, остаток `dV` и `sim_version` (хэш исходников симулятора, чтобы не смешивать датасеты разных версий физики). Для большого объёма разбейте JSONL на шарды и запустите по процессу на ноду.

GRPO (`TRL`): награда считается в пуле процессов, который создаётся один раз на весь прогон.

```python
from simulator.batch import make_grpo_reward

trainer = GRPOTrainer(..., reward_funcs=[make_grpo_reward()],
                      args=GRPOConfig(..., remove_unused_columns=False))  # колонка "mission" в датасете
```

Миссия берётся из колонки `mission` датасета (лучше хранить её JSON-строкой: колонка-словарь в HF `datasets` превращается в Arrow-структуру с общим набором ключей), иначе из блока `<mission>` в промпте. Пул запускается через `spawn` (безопасно после инициализации CUDA), поэтому код обучения должен быть под `if __name__ == "__main__":`. При нескольких рангах на ноде ядра делятся по `LOCAL_WORLD_SIZE`.

Награда (docs/07, раздел 3) с двумя защитами, чтобы валидная ракета никогда не получала меньше, чем мусорный ответ:

| Исход | Награда |
| :--- | :--- |
| Невалидный ответ (JSON, неизвестная или запрещённая деталь, NaN, > 6 ступеней) | `-3.0` |
| Не оторвалась от стола (стартовый TWR < 1) | `-1.5` |
| Взлетела и погибла (переворот, вращение, падение, нехватка `dV`, ...) | от `-1` до `+1` по прогрессу (высота + горизонтальная скорость) |
| Стабильная орбита, но не та высота или наклонение | `+2 − 0.25` за каждую ширину допуска сверх допуска, штраф ограничен 1 (итого от `+1` до `+2`) |
| Миссия выполнена | `+10` (+ бонус за экономию бюджета/массы) |
| Превышен бюджет (`max_budget`) или стартовая масса (`max_start_mass_t`) | ещё `-2.5` (без бонуса), но не ниже `-2.9` |

Ответ, на котором симулятор упал с исключением, тоже получает `-3`, но помечается `sim_exception: true` с трейсбеком: это баг симулятора, о нём нужно сообщить. Параметры награды лежат в `REWARD_PARAMS`. Тесты: `pytest tests/test_batch.py`.

---

## Сборка претрейн-датасета и запуск Stage 1 в датацентре (GPU Docker)

> Для **Этапа 2 (Midtrain)** локальная сборка датасета, Colab GPU и стратифицированный эвал описаны в [STAGE_2_MIDTRAIN_REPORT.md](docs/reports/STAGE_2_MIDTRAIN_REPORT.md) (`python -m data.midtrain_dataset`, `scripts/colab_run_stage2.py`, `python -m eval.midtrain_eval`). Ниже приведён сценарий для Stage 1.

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
