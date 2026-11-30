# Этап 3: Long Context (🟠 Длинный контекст и 3D-телеметрия полётов)

> **📝 Текст для стикера (коротко):**
> `Event-driven 3D flight logs: dense telemetry on burns & Max-Q + analytical Time-Warp on orbits (4k-8k ctx)`

---

## 1. Что это за этап по-человечески

Модель уже понимает физику и знает, как устроены детали на земле (статика). Теперь ей нужно научиться понимать **динамику реального 3D-полёта во времени**: как ракета разгоняется сквозь атмосферу, почему её может закрутить по крену (`Roll`), в какой момент наступает максимальное давление воздуха (`Max-Q`) и как выглядит успешный (или аварийный) выход на орбиту.

Для этого мы расширяем окно контекста модели (с 1024 до 4096–8192 токенов, сдвигая базу `RoPE` через YaRN/NTK scaling) и кормим её длинными «чёрными ящиками» (бортовыми журналами полётов).

---

## 2. Два критических вопроса (и правильные ответы на них)

### Вопрос А: Почему НЕЛЬЗЯ брать готовые логи SpaceX с Kaggle?
На Kaggle есть реальная посекундная телеметрия запусков Falcon 9 и Starship. Но использовать её для нашей модели **вредно**:
* На **Земле** первая космическая скорость $\approx 7800\text{ м/с}$, атмосфера тянется до $100\text{ км}$.
* На **Кербине** первая космическая скорость $\approx 2280\text{ м/с}$, атмосфера заканчивается на $70\text{ км}$.
Если смешать эти данные в логах, модель начнёт разгонять кербальские ракеты до 8 км/с и строить огромных монстров там, где нужен один бак. Поэтому все полетные логи должны строго подчиняться **физике Кербина**.

### Вопрос Б: Как логировать миссии, которые длятся «сутки» или «месяцы»?
Если записывать каждую секунду суточного перелёта к Муне, получится 86 400 одинаковых бесполезных строк вида «летим в пустоте».  
Секрет космонавтики в том, что **двигатели работают только ~3–5 минут за весь полёт**, а 99.9% времени корабль летит по инерции в вакууме по законам Кеплера (как делает кнопка `Time Warp` в KSP).

Поэтому мы используем формат **Event-Driven Telemetry (телеметрия по событиям)**:
* **Активные фазы** (старт, проход плотной атмосферы, зона Max-Q, манёвры двигателей) пишутся **плотно** (каждые 2–5 секунд).
* **Свободный полёт в вакууме** сжимается в **одну аналитическую строчку `[TIME WARP]`**.

---

## 3. Откуда берутся данные (3D-симулятор на Python + опционально MechJeb2)

Нагенерить тысячи разных полётов руками внутри игры KSP заняло бы недели. Поэтому логи генерирует наш Python-симулятор `src/simulator/kerbin_sim.py`. Один полёт до орбиты занимает около 40–50 мс на ядро, а `simulator.batch` раскладывает прогон на все ядра кластера.

### Как устроен 3D-симулятор `kerbin_sim.py`
Это не 3D-движок с графикой, а честная 3D-динамика в физике KSP 1.12.5 (подробно — [10_SIMULATOR_GUIDE.md](10_SIMULATOR_GUIDE.md), почему так — [09_SIMULATOR_DESIGN_DECISIONS.md](09_SIMULATOR_DESIGN_DECISIONS.md)):

* **Динамика.** Положение и скорость в инерциальной системе с центром в Кербине, RK4 с шагом 0.2 с в плотном воздухе (длиннее выше, где напор меньше 1 кПа), точечная гравитация, вращающаяся атмосфера, 175 м/с вращения Кербина на старте.
* **Воздух как в игре.** USSA-1976, сжатый ×0.8 по высоте, давление из таблицы, снятой в KSP, солнечный нагрев у земли 17–26 K. Экспонента `1.225 · exp(−h/5600)` из ранних черновиков больше не используется: у тропопаузы она ошибается в плотности на 25–40 %.
* **Детали.** Все 238 деталей каталога (`ksp_parts_catalog.json`) с массами, тягой, кривыми `Isp`, drag-кубами и узлами из файлов игры. Пулы топлива по типу (LFO, LiquidFuel, Xenon, монотопливо), отстрел ступеней как в KSP.
* **Аэродинамика.** Стоковые drag-кубы и кривые `Physics.cfg`, подъёмная сила корпуса и перьев по формулам KSP.
* **Автопилот** как ascent guidance MechJeb: вертикальный подъём, кивок, гравитационный разворот, ограничение газа на Max-Q, MECO на целевом апоцентре, Кеплер до апоцентра (событие `TIME_WARP`, в тексте лога — `[TIME WARP]`), скругление узлом.
* **Детекторы аварий** (порог — замеры в игре через kRPC, docs/09):
  * `ERR_AERO_FLIP` — угол атаки сверх того, что держат подвес, маховики и управляемые перья;
  * `ERR_ROLL_SPIN` — крен от одиночного пера, который маховики не держат дольше 1 с;
  * `ERR_NO_CONTROL` — кивок без подвеса, маховика и управляемых перьев;
  * `ERR_LOW_TWR`, `ERR_DV_SHORT`, `ERR_CRASH`;
  * несовпадение орбиты (`ERR_ALT_MISMATCH`, `ERR_INC_MISMATCH`).
  * Перегрузка только измеряется: в KSP предела нет.

Лог полёта строит `simulator.kerbin_sim.format_flight_log(result)`: плотная телеметрия каждые 5 с на активных участках и события (`LIFTOFF`, `GRAVITY_TURN`, `MAX_Q`, `STAGE_SEP`, `MECO`, `TIME_WARP`, `BURN_START`, `TRIM`, `BURN_END`, `ORBIT`, `FAIL`). Массовая генерация:

```bash
PYTHONPATH=src python -m simulator.batch run jobs.jsonl out.jsonl --workers 32 --telemetry
```

Каждая строка `jobs.jsonl` содержит `{"mission": ..., "rocket": ..., "flight_plan": ...}` или `{"mission": ..., "completion": "<текст модели>"}`. На выходе — вердикт, награда, ключевые числа полёта, `sim_version` и (с `--telemetry`) телеметрия.

*Сверка с игрой.* Симулятор сверен с реальной KSP 1.12.5 через kRPC: данные деталей — по файлам игры (`scripts/ksp_calibration/extract_ksp_parts.py`), аэродинамика — замерами на столе (`krpc_calibrate.py zoo`), полёты — тестовым флотом (`krpc_calibrate.py fleet`, `game_vs_sim.py`). Результаты и открытые расхождения — в docs/09 и `docs/reports/SIMULATOR_238_PROGRESS.md`.

---

## 4. Как выглядит 1 пример в файле `long_context.jsonl`

Реальный лог эталонной ракеты (FL-T400 + Terrier над FL-T800 + Swivel + 4 пера, нагрузка 1.2 т, орбита 85 км / 10°): строки телеметрии и `STATUS:` выдаёт `format_flight_log(result)`, а 2-строчную шапку (`[FLIGHT_LOG #...]` и `Mission: ... | Rocket: ...`) добавляет сериализатор датасета Stage 3 поверх `format_flight_log()` (используя канонические токены деталей и разделители `[STAGE_SEP]`):

```text
[FLIGHT_LOG #1408]
Mission: Target Orbit 85x85km, Inc=10.0 deg | Rocket: STG2(PAYLOAD_1.2T, TANK_FLT400, ENG_TERRIER) [STAGE_SEP] STG1(DECOUPLER, TANK_FLT800, ENG_SWIVEL, FINS_BASIC SYM_X4) [STAGE_SEP]
T+000.0s: [LIFTOFF] Liftoff, TWR=1.71, stage 1
T+000.0s: Alt=0.1km, Vel=0m/s, Pitch=90, AoA=0.0, RollRate=0.0, Q=0.0kPa, G=1.7, Thr=100%, Ap=0.1km, Stage=1
T+005.0s: Alt=0.2km, Vel=37m/s, Pitch=90, AoA=0.1, RollRate=0.0, Q=0.7kPa, G=1.8, Thr=100%, Ap=0.2km, Stage=1
T+010.0s: Alt=0.4km, Vel=76m/s, Pitch=90, AoA=0.2, RollRate=0.0, Q=3.2kPa, G=1.8, Thr=100%, Ap=0.7km, Stage=1
T+015.0s: Alt=0.9km, Vel=120m/s, Pitch=90, AoA=0.2, RollRate=0.0, Q=7.3kPa, G=1.9, Thr=100%, Ap=1.7km, Stage=1
T+015.6s: [GRAVITY_TURN] Pitch kick 16.0 deg, plane azimuth 80.0 (surface heading 79.2)
T+020.0s: Alt=1.6km, Vel=151m/s, Pitch=74, AoA=8.5, RollRate=0.0, Q=10.7kPa, G=1.4, Thr=75%, Ap=2.8km, Stage=1
T+025.0s: Alt=2.4km, Vel=175m/s, Pitch=74, AoA=1.6, RollRate=0.0, Q=13.0kPa, G=1.5, Thr=75%, Ap=3.9km, Stage=1
T+030.0s: Alt=3.3km, Vel=207m/s, Pitch=72, AoA=0.1, RollRate=0.0, Q=16.1kPa, G=1.6, Thr=75%, Ap=5.3km, Stage=1
T+035.0s: Alt=4.4km, Vel=243m/s, Pitch=67, AoA=0.1, RollRate=0.0, Q=19.5kPa, G=1.7, Thr=75%, Ap=7.0km, Stage=1
T+040.0s: Alt=5.6km, Vel=285m/s, Pitch=63, AoA=0.1, RollRate=0.0, Q=22.8kPa, G=1.8, Thr=75%, Ap=9.0km, Stage=1
T+045.0s: Alt=6.9km, Vel=334m/s, Pitch=59, AoA=0.1, RollRate=0.0, Q=26.0kPa, G=2.0, Thr=75%, Ap=11.4km, Stage=1
T+050.0s: Alt=8.5km, Vel=392m/s, Pitch=56, AoA=0.1, RollRate=0.0, Q=28.7kPa, G=2.1, Thr=75%, Ap=14.2km, Stage=1
T+051.2s: [MAX_Q] Max-Q 29.1 kPa
T+055.0s: Alt=10.2km, Vel=459m/s, Pitch=52, AoA=0.1, RollRate=0.0, Q=28.7kPa, G=2.2, Thr=75%, Ap=17.5km, Stage=1
T+060.0s: Alt=12.1km, Vel=535m/s, Pitch=49, AoA=0.1, RollRate=0.0, Q=27.0kPa, G=2.3, Thr=75%, Ap=21.3km, Stage=1
T+065.0s: Alt=14.2km, Vel=619m/s, Pitch=46, AoA=0.1, RollRate=0.0, Q=24.0kPa, G=2.5, Thr=75%, Ap=25.9km, Stage=1
T+070.0s: Alt=16.6km, Vel=711m/s, Pitch=44, AoA=0.1, RollRate=0.0, Q=20.0kPa, G=2.6, Thr=75%, Ap=31.2km, Stage=1
T+071.9s: [STAGE_SEP] Stage 1 burnout -> decoupled
T+071.9s: [IGNITION] Stage 2 active
T+075.1s: Alt=19.2km, Vel=763m/s, Pitch=42, AoA=0.1, RollRate=0.0, Q=13.7kPa, G=1.1, Thr=75%, Ap=35.1km, Stage=2
T+080.1s: Alt=21.7km, Vel=794m/s, Pitch=40, AoA=0.2, RollRate=0.0, Q=9.0kPa, G=1.6, Thr=100%, Ap=37.8km, Stage=2
T+085.1s: Alt=24.3km, Vel=843m/s, Pitch=38, AoA=0.2, RollRate=0.0, Q=6.2kPa, G=1.6, Thr=100%, Ap=41.4km, Stage=2
T+090.1s: Alt=26.9km, Vel=896m/s, Pitch=36, AoA=0.2, RollRate=0.0, Q=4.2kPa, G=1.7, Thr=100%, Ap=45.1km, Stage=2
... (каждые 5 с до апоцентра; Кеплер-участок одной строкой) ...
T+133.9s: [MECO] Target Ap reached: Ap=85.0 km
T+173.1s: [ATMO_EXIT] Left the atmosphere, Ap=85.0 km
T+220.1s: [TIME WARP] Coasted 47 s toward Ap=85.0 km
T+220.1s: [BURN_START] Circularize at Ap: attitude PROGRADE, dV=880 m/s, est. burn 39 s, stage 2
T+277.3s: [TRIM] Trim burn 3 m/s (orbit 84.0x85.6 km)
T+315.3s: [BURN_END] Orbit Ap=85.0 km, Pe=84.7 km, Inc=10.00 deg
T+315.3s: [ORBIT] Stable orbit 84.7x85.0 km, inc 10.00 deg
STATUS: ORBIT_SUCCESS.
```

### 4.1. Спецификация пайплайна Stage 3 (параметры перед реализацией)
* **Стартовый чекпоинт и контекст:** обучение стартует с `artifacts/checkpoints/stage2_midtrain/stage2_model.pt` (`seq_len=1024`, `rope_theta=10000.0` в [`src/model/config.py`](../src/model/config.py) и [`src/model/transformer.py`](../src/model/transformer.py)). Для длинных логов необходимо задать целевое окно (`2048` для быстрого MVP или `4096–8192` через YaRN/NTK-масштабирование `rope_theta`) с проверкой, что позиционные сдвиги не нарушают Этаж 5 (`FrozenStageAccumulatorLayer`).
* **Инварианты Этажа 5 и токенизатора:** каждый документ в `.bin`-шарде оборачивается в `<s> ... </s>`. Если в шапке лога присутствуют канонические токены деталей (`PAYLOAD_*`, `TANK_*`, `ENG_*`, `SYM_X*`), ступени разделяются через `[STAGE_SEP]` и отделяются от последующей телеметрии граничным токеном (например, `[STAGE_SEP]` или `[CALC]`), чтобы паспорта `752..758` не протекали через лог. Коды `SIM_EXTRA_ERROR_CODES` (`ERR_CRASH`, `ERR_ALT_MISMATCH`, `ERR_MASS_LIMIT`, `ERR_INVALID_DESIGN`) остаются подсловами BPE (не пересобирая 8K-токенизатор).
* **Баланс датасета:** перед сборкой фиксируются целевые доли успешных орбитальных миссий и аварийных логов (`ERR_AERO_FLIP`, `ERR_LOW_TWR`, `ERR_DV_SHORT`, `ERR_NO_CONTROL`, `ERR_INC_MISMATCH`, `ERR_ALT_MISMATCH`), а также доля Data Replay из Stage 1–2 против катастрофического забывания.

---

## 5. Опциональное упрощение для быстрого MVP

Если на первом этапе мы хотим быстрее дойти до работающей орбитальной ракеты (как в примере с Connect Four на доске Miro), этот этап можно сделать коротким: обучать модель в контексте `2048` токенов на полётах длительностью до выхода на орбиту Кербина (~30–60 строк телеметрии на один полёт), без суточных межпланетных экспедиций — их легко добавить позже на следующем витке.

---

*Предыдущий шаг: [02_STAGE_2_MIDTRAIN.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/02_STAGE_2_MIDTRAIN.md)*  
*Следующий шаг: [04_STAGE_4_FORMAT_FOLLOWING.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/04_STAGE_4_FORMAT_FOLLOWING.md)*
