# Инструкция для агента и разработчика (`AGENTS.md`)

Этот файл — точка входа для любого ИИ-агента или разработчика, который открывает директорию `/Users/daniil.stankevych/Code/Hw/RLDL/model`.

---

## 1. О чём этот проект
Мы строим с нуля компактную специализированную нейросеть (~100M параметров) **«Rocket Design & Flight Planning»** для проектирования ракет и расчёта предполётной циклограммы запуска в физике **Kerbal Space Program (KSP)**.

* **Вход модели:** строгий JSON `<mission>` (`payload`, `milestones`, `constraints`, `available_parts`).
* **Выход модели:** черновик рассуждений `<think>...</think>` (с расчётами, проверкой 3D-устойчивости и `[BACKTRACK]`) + строгий JSON `<rocket>` и `<flight_plan>`.
* **Ключевая фишка архитектуры:** гибридный 12-слойный трансформер (`d_model=768`, словарь BPE `8 192`), где слои **5 и 6** — заранее настроенные и замороженные технические слои-калькуляторы (сложение масс/цен ступени и расчёт $\text{TWR}$ / $\Delta v$ Циолковского), пишущие точные числа в выделенные слоты `752..767` сквозного коридора (`Residual Stream`).

---

## 2. В каком порядке читать документацию

Читай файлы строго по порядку:
1. [00_ARCHITECTURE_AND_OVERVIEW.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/00_ARCHITECTURE_AND_OVERVIEW.md) — общая карта, вход/выход, гибридная архитектура и план модулей.
2. [08_PARTS_AND_CONSTANTS_REFERENCE.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/08_PARTS_AND_CONSTANTS_REFERENCE.md) — **единый источник истины** по константам Кербина и ТТХ всех деталей (использовать и в симуляторе, и в эмбеддингах модели).
3. [01_STAGE_1_PRETRAIN.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/01_STAGE_1_PRETRAIN.md) — обучение токенизатора 8K, настройка/заморозка слоёв 5–6, претрейн на физике.
4. [02_STAGE_2_MIDTRAIN.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/02_STAGE_2_MIDTRAIN.md) — KSP Wiki, `.craft`, синтетические расчёты ступеней.
5. [03_STAGE_3_LONG_CONTEXT.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/03_STAGE_3_LONG_CONTEXT.md) — быстрый 3D-симулятор `kerbin_sim.py` и event-driven телеметрия.
6. [04_STAGE_4_FORMAT_FOLLOWING.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/04_STAGE_4_FORMAT_FOLLOWING.md) — строгий JSON-to-JSON SFT с `available_parts` и `milestones`.
7. [05_STAGE_5_PREFERENCE_OPTIMIZATION_RFT_DPO.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/05_STAGE_5_PREFERENCE_OPTIMIZATION_RFT_DPO.md) — RFT (Rejection Sampling) / DPO с оценкой от симулятора.
8. [06_STAGE_6_REASONING.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/06_STAGE_6_REASONING.md) — генерация `<think>` через Top-Down сборку + намеренную поломку (Sabotage).
9. [07_STAGE_7_RLVR_AND_DEMO.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/07_STAGE_7_RLVR_AND_DEMO.md) — GRPO (`TRL`) с наградой от `kerbin_sim.py` + запуск в реальном KSP через `kRPC`.
10. [09_SIMULATOR_DESIGN_DECISIONS.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/09_SIMULATOR_DESIGN_DECISIONS.md) — почему симулятор устроен именно так: решения, компромиссы, неочевидные места и открытые вопросы. Обязательно перед правкой `simulator/` или `demo/craft_export.py`.
11. [10_SIMULATOR_GUIDE.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/10_SIMULATOR_GUIDE.md) — симулятор за 2 минуты: модули, контракты, фазы полёта, физика, правила сборки, ошибки и награда, сверка с игрой.
12. [reports/SIMULATOR_238_PROGRESS.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/reports/SIMULATOR_238_PROGRESS.md) — текущий ход работ по переводу симулятора и экспорта на 238 деталей: что сделано, что найдено в игре, что открыто и что дальше.

### Актуальный статус и отчёты по завершённым этапам (читать для быстрого онбординга)
* **[STAGE_2_MIDTRAIN_REPORT.md](file:///Users/daniil.stankevych/Code/HW/RLDL/model/docs/reports/STAGE_2_MIDTRAIN_REPORT.md)** — **текущая отправная точка перед Этапом 3:** итоги Stage 2 (Midtrain на `NVIDIA L4`), принятые решения по датасету и балансу `[CALC]`/`Replay`, фикс Этажа 5 (`SYM_X3+` `Isp_vac`), результаты абляции Этажей 5–6 (`100%` parse rate, деградация 28×/17× при обнулении `759..767`), эффект `RMSNorm` и чекпоинт `stage2_model.pt`.
* **[STAGE_1_PRETRAIN_REPORT.md](file:///Users/daniil.stankevych/Code/HW/RLDL/model/docs/reports/STAGE_1_PRETRAIN_REPORT.md)** — базовый претрейн, токенизатор `8K`, паспорта деталей в `752..767` и инварианты `AdamW` / `bf16`.

### Воркфлоу-скилы репозитория (`.agents/skills/`)
Перед правкой кода или запуском обучения обязательно активируй профильный скил (открываются автоматически в Antigravity или читаются напрямую):
* [`rocket-physics-corridor`](.agents/skills/rocket-physics-corridor/SKILL.md) — защита слотов `752..767`, замков `AdamW`/hook, границ `STAGE_BOUNDARY_TOKENS`, Этажей 5–6 и 8K-токенизатора.
* [`rocket-dataset-and-eval`](.agents/skills/rocket-dataset-and-eval/SKILL.md) — сборка JSONL/`.bin` (защита от `\u2028`, протечек между документами, BPE-ограничений) и стратифицированный эвал/абляция.
* [`rocket-sim-and-catalog`](.agents/skills/rocket-sim-and-catalog/SKILL.md) — единый каталог 238 деталей, паритет с `docs/08`, общий контракт `stage_layout`/`payload_build`, правила KSP/`kRPC` без трогания `Chill_zone`.
* [`rocket-gpu-workflow`](.agents/skills/rocket-gpu-workflow/SKILL.md) — обязательный локальный smoke-тест до GPU, `fp16`/`bf16`, чанкованная загрузка на Colab (`<=40 MiB`), git-гигиена и закрытие этапа отчётом.
* [`rocket-docs-and-decisions`](.agents/skills/rocket-docs-and-decisions/SKILL.md) — **обязательный Definition of Done:** фиксация *причин* решений («почему», а не только «что»), отброшенных вариантов, кросс-поиск устаревших мест по `docs/00..10` и синхронизация `README`/`AGENTS`.

---

## 3. Порядок реализации кода (Roadmap для агента)

Не начинай с нейросети! Код пишется строго в таком порядке:

1. **Этап А: Физический движок и справочник (`simulator/`)**
   * Реализовать `constants.py` и `parts.py` строго по [08_PARTS_AND_CONSTANTS_REFERENCE.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/08_PARTS_AND_CONSTANTS_REFERENCE.md).
   * Реализовать `kerbin_sim.py` (3D-динамика подъёма, проверка `TWR`, `Max-Q`, `ERR_AERO_FLIP`, `ERR_ROLL_SPIN`, `ERR_INC_MISMATCH`, орбитальный дожиг). Предела перегрузки нет — как и в KSP: пиковая перегрузка только измеряется.
   * Написать юнит-тесты: проверить, что эталонная 2-ступенчатая ракета выходит на орбиту Кербина 85 км, а сломанная (без перьев / без gimbal и маховика / неверным азимутом) стабильно ловит соответствующий `ERR_*`.
2. **Этап Б: Генератор миссий и осмысленных ракет (`data/`)**
   * Реализовать Top-Down сборщик ракет (сверху вниз по шаблону ступени) + модуль намеренной поломки (Sabotage) для генерации пар `(good_solution, broken_solution)`.
   * Реализовать сериализацию в форматы для этапов Midtrain, Long Context, Format SFT и Reasoning (`<think>`).
3. **Этап В: Токенизатор и гибридный трансформер (`model/`)**
   * Обучить BPE-токенизатор на `8 192` токена с фиксированными спец-токенами и именами всех деталей.
   * Собрать 12-слойный Transformer (`d_model=768`, `tied_embeddings=True`).
   * Вшить паспорта деталей в эмбеддинги (`752..756`), отдельно обучить/настроить и заморозить Слой 5 (Attention-сумматор) и Слой 6 (FFN-калькулятор `TWR`/`dV`/`G_max`).
4. **Этап Г: Пайплайн обучения и демо (`train/` и `demo/`)**
   * Последовательно прогнать SFT/Pretrain этапы и финальный `GRPOTrainer` (`TRL`) с функцией награды от `kerbin_sim.py`.
   * Подключить экспорт `.craft` + автопилот через `kRPC` для живого запуска в KSP.

---

## 4. Жёсткие инварианты (что запрещено менять без пересборки всего пайплайна)

1. **Только физика Кербина:** не подмешивать данные запусков Земли (SpaceX/NASA) в полётную телеметрию и расчёты $\Delta v$.
2. **Единый каталог деталей:** симулятор, генератор датасетов и эмбеддинги модели обязаны брать числа строго из одного источника ([08_PARTS_AND_CONSTANTS_REFERENCE.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/08_PARTS_AND_CONSTANTS_REFERENCE.md)).
3. **Замок на слотах `752..767` и слоях 5–6:** обучаемые слои (1–4 и 7–12) не имеют права писать в координаты `752..767` (маска на выходе), а веса Этажей 5 и 6 всегда имеют `requires_grad = False`.
4. **Без естественного языка на входе:** вход модели на этапах 4–7 — всегда строгий JSON `<mission>` с `available_parts` и `milestones`.
5. **Обязательное 3D:** симулятор обязан проверять азимут/наклонение орбиты, управление (Gimbal/SAS) и 3D-симметрию стабилизаторов (`ERR_ROLL_SPIN`).

---

## 5. Правило закрытия любой задачи (Definition of Done)

Ни одна нетривиальная задача (новая фича, исправление бага, смена контракта, доработка симулятора/каталога/модели/пайплайна или ребейз на свежий `main`) **не считается завершённой и не коммитится**, пока не выполнены три условия:

1. **Зафиксированы принятые решения и *почему*:** в профильном документе (`docs/09`, целевой спеке `docs/00..10` или отчёте `docs/reports/`) записаны не только изменения в коде, но и **контекст**, **почему выбрано именно это решение**, **отвергнутые альтернативы**, **известные ограничения/открытые вопросы** и точные результаты прогнанных проверок.
2. **Активирован [`rocket-docs-and-decisions`](.agents/skills/rocket-docs-and-decisions/SKILL.md):** пройдена матрица влияния по `git diff`, выполнен `rg`-поиск устаревших утверждений по `docs/`, обновлены [README.md](file:///Users/daniil.stankevych/Code/HW/RLDL/model/README.md) / `AGENTS.md` (если менялись модули, чекпоинты или статус этапов).
3. **Пройдены проверки после финальных правок:** относительные ссылки в `.md` целы, `pytest` (включая `test_sim_params_match_reference_doc`) и `ruff` пройдены без несогласованных пропусков.
