# 10. Симулятор `kerbin_sim`: быстрый гайд

Двухминутное погружение для ИИ-агента и человека. Числа живут в [08_PARTS_AND_CONSTANTS_REFERENCE.md](08_PARTS_AND_CONSTANTS_REFERENCE.md), а причины решений, компромиссы и открытые вопросы — в [09_SIMULATOR_DESIGN_DECISIONS.md](09_SIMULATOR_DESIGN_DECISIONS.md). Текущий ход работ описан в [reports/SIMULATOR_238_PROGRESS.md](reports/SIMULATOR_238_PROGRESS.md).

---

## 1. Что это и зачем

`kerbin_sim` получает задание (`<mission>`), ракету (`<rocket>`) и план полёта (`<flight_plan>`), летит в физике KSP 1.12.5 и выдаёт исход (`SimResult`). На нём держатся:
- синтетические логи этапа 3;
- оценка ответов модели на этапах 5–7 (RFT/DPO/GRPO);
- проверка `<think>` на этапе 6.

Устройство:
- чистый Python stdlib без зависимости от установленной KSP (каталог деталей лежит в JSON);
- около 40–50 мс на полёт;
- все числа деталей взяты из файлов игры, а правила полёта проверены полётами в KSP через kRPC.

## 2. Карта модулей

```
src/simulator/
  constants.py        константы Кербина, кривые Physics.cfg, SIM_PARAMS, коды ошибок
  ksp_parts_catalog.json  238 деталей: паспорт (7 чисел) + геометрия, кубы, узлы, топливо
  parts.py            PartSpec, KSP_PARTS_CATALOG, PAYLOAD_*, payload_build, stage_layout
  vehicle.py          Vehicle: ступени, пулы топлива, отстрел, кубы стека, управляемость
  aero.py             стоковое сопротивление (drag-кубы) и подъёмная сила KSP
  atmosphere.py       воздух Кербина: давление из игры, температура с солнечным нагревом
  ksp_air.py          таблицы воздуха (генерируются scripts/ksp_calibration/build_air_tables.py)
  orbit.py            векторы, Кеплер, кадры, наклонение
  kerbin_sim.py       полёт: RK4, автопилот, детекторы аварий, simulate_mission, format_flight_log
  mission.py          разбор <mission> / <flight_plan>, DesignError
  batch.py            массовый прогон, награда, функция награды для TRL GRPO
  replay.py           полёт по жёсткой программе управления (сверка с игрой)
src/demo/
  craft_export.py     <rocket> -> настоящий .craft KSP 1.12.5
  ksp_files.py        чтение установленной KSP (поиск установки, ConfigNode, шаблоны)
scripts/
  extract_ksp_parts.py               генерирует ksp_parts_catalog.json из файлов игры
  ksp_calibration/extract_ksp_parts.py  сверяет каталог и физику с файлами игры
  ksp_calibration/test_fleet.py      тестовые ракеты: FLEET, ZOO, ZOO_EXPANDED
  ksp_calibration/make_test_crafts.py   экспорт тестовых ракет + предсказания симулятора
  ksp_calibration/krpc_calibrate.py  замеры и полёты в игре (aero, lift, zoo, fleet, climate)
  ksp_calibration/game_vs_sim.py     одна программа управления в игре и в симуляторе
```

```
<mission> + <rocket> + <flight_plan>
        │
        ▼
 parse_mission / Vehicle.from_rocket_json (stage_layout, payload_build) / parse_flight_plan
        │            └─ ошибка модели → ERR_INVALID_DESIGN (без исключения)
        ▼
 пред-полётные нарушения: ERR_BUDGET, ERR_MASS_LIMIT
        ▼
 _Flight.run():  старт → подъём (кивок, гравитационный разворот, Max-Q, MECO)
                 → Кеплер до апоцентра → скругление (узел) → доводка
        ▼
 SimResult (status, error_code, violations, orbit, max_q, max_g, events, telemetry)
        ▼
 batch.evaluate → награда (docs/07)         craft_export → .craft → KSP (kRPC)
```

## 3. Контракты

**Вход** — строгий JSON:
- `mission` — `payload.mass_t`, одна веха `ORBIT` (`alt_km`, `inc_deg`, допуски по желанию), `constraints` (`max_budget`, `max_start_mass_t`);
- `rocket` — `stages_top_down`: список ступеней сверху вниз, у каждой `parts` из токенов каталога, `SYM_X*` (умножает предыдущую деталь) и `PAYLOAD_*`;
- `flight_plan` — `launch_azimuth_deg`, `gravity_turn_start_m`, `initial_pitch_deg`, `max_q_throttle_pct`, `milestone_burns` (скругление в апоцентре).

**Выход** — `SimResult`: `success`, `status` (`ORBIT` / `ORBIT_MISMATCH` / `FAILED` / `INVALID`), `error_code`, `violations`, `orbit`, `max_q_pa`, `max_g`, `cost`, `start_mass_t`, `launch_twr`, `dv_remaining_vac_ms`, `events`, `telemetry`.

```python
from simulator import simulate_mission
from simulator.batch import evaluate

mission = {
    "payload": {"mass_t": 1.2, "crew": 1},
    "milestones": [{"type": "ORBIT", "body": "KERBIN", "alt_km": 85, "inc_deg": 10.0}],
    "constraints": {"max_budget": 12000, "max_start_mass_t": 24.0},
}
rocket = {"stages_top_down": [
    {"stage": 2, "parts": ["PAYLOAD_1.2T", "TANK_FLT400", "ENG_TERRIER"]},
    {"stage": 1, "parts": ["DECOUPLER", "TANK_FLT800", "ENG_SWIVEL", "FINS_BASIC", "SYM_X4"]},
]}
plan = {
    "launch_azimuth_deg": 80, "gravity_turn_start_m": 1000, "initial_pitch_deg": 16,
    "max_q_throttle_pct": 75,
    "milestone_burns": [{"milestone_idx": 0, "trigger": "AT_APOAPSIS", "attitude": "PROGRADE",
                         "throttle_pct": 100, "action": "CIRCULARIZE", "target_pe_km": 85}],
}

res = simulate_mission(mission, rocket, plan)
print(res.status, f"{res.orbit.pe_alt_m / 1000:.1f} x {res.orbit.ap_alt_m / 1000:.1f} km")
# ORBIT 84.7 x 85.0 km   (max-Q 29.1 kPa, max G 2.67, cost 3190)
print(evaluate(mission, rocket=rocket, flight_plan=plan)["reward"])  # 12.05
```

Запуск: `PYTHONPATH=src python ...`. Массовый прогон: `PYTHONPATH=src python -m simulator.batch run in.jsonl out.jsonl [--workers N] [--telemetry]`.

## 4. Фазы полёта и автопилот

1. **Старт и вертикальный подъём** до `gravity_turn_start_m` (на практике 0.5–1.5 км).
2. **Кивок** на `initial_pitch_deg` (8–16° для обычных ракет, 20–25° для очень тяговооружённых), затем **гравитационный разворот**: тангаж следует за прогрейдом, который в 30–50 км плавно переходит от поверхностного к орбитальному.
   - Курс ведёт в плоскость орбиты. `launch_azimuth_deg` — **инерциальный** азимут на старте: `i = acos(cos(широта) · sin(азимут))`, вращение Кербина автопилот гасит сам.
   - Выше 10 кПа газ ограничен `max_q_throttle_pct`.
   - На целевом апоцентре MECO (с плавным сбросом газа в последние 3 км); если сопротивление съело апоцентр — повторное включение.
3. **Пассивный участок до апоцентра** — аналитический Кеплер («time warp»), без шагов интегрирования.
4. **Скругление** — узел в апоцентре, прожиг центрирован на узле, вектор пересчитывается каждый шаг как в KSP (`GetBurnVector`). Если Ap и Pe разошлись больше чем на 1 км, делается доводка до 100 м/с.

Ориентация **кинематическая**: поворот с ограниченной скоростью (5 °/с с подвесом или маховиком, 2 °/с на встроенном маховике капсулы), без моментов инерции. Это главный компромисс (docs/09 §6).

## 5. Физика коротко

- **Динамика.** 3D, инерциальная система с центром в Кербине, RK4 с шагом 0.2 с в плотном воздухе (длиннее при `q < 1 кПа`), точечная гравитация, вращающаяся атмосфера.
- **Воздух.** USSA-1976, сжатый ×0.8 по высоте, плюс давление из таблицы игры и солнечный нагрев у земли на 17–26 K (`kerbin_air`; время старта задаётся `hour_angle_deg`).
- **Двигатели.** Постоянный массовый расход, `Isp(p)` по кривой `atmosphereCurve` игры: эрмитова интерполяция по трём ключам (`isp_zero_atm`) или явная кривая (у Aerospike их пять). SRB не дросселируются и не глушатся.
- **Топливо.** Пулы по типу: `LFO`, `LiquidFuel` (NERV), `XenonGas` (Dawn), `MonoPropellant`. Двигатель на чужом топливе не зажигается. Twin-Boar несёт встроенный бак. Каждая ступень пьёт только из своих баков.
- **Сопротивление.** Стоковые drag-кубы 238 деталей и кривые `Physics.cfg`.
  - Кольцо навстречу потоку считается, только если у соседних узлов разный класс размера (`KSP_NODE_SIZE`).
  - Кожух у двигателя, под которым есть деталь; Terrier с кожухом всегда.
  - Радиальные детали, крепящиеся основанием (`radial_mount == "base"`), лежат на боку: их торцы идут в боковые грани.
- **Подъёмная сила.** Корпус и перья по формулам KSP. Управляемые перья (AV-R8, Delta-Deluxe, хвостовое) дают управляющую силу и рулят двигателями без подвеса.
- **Устойчивость.**
  - Симметричные перья (`SYM_X3+`) флюгируют, угол атаки ограничен управляющей силой; кувырок только за 30°.
  - Без перьев требуемая сила — `0.2 ×` подъёмная сила корпуса (коэффициенты замерены в игре на одной компоновке, см. открытые вопросы).
- **Крен.** Его создаёт только одиночное перо без пары, и только потоком поперёк своей плоскости. Перо доворачивает ракету до положения «ребром» и останавливается. `ERR_ROLL_SPIN` засчитывается, если крен выше 40 °/с держится 1 с (`ROLL_SPIN_HOLD_S`).
- **Перегрузка** только измеряется: в KSP предела нет.

## 6. Правила сборки (`stage_layout`, общие для симулятора и экспорта)

- **Радиальные детали** (`attach_mode == "radial"`: перья, антенны, панели, радиальные баки, двигатели и разделители, RCS и т. п.) и **навесные ускорители** (SRB, FL-C1000, Twin-Boar с `SYM_X2+`) крепятся к **хосту** ступени — её первому баку, SRB в стеке или двигателю со встроенным баком. Без хоста конструкция невалидна.
- **Стек**: по одной детали, сверху вниз: `top_only` (конусы, парашюты, Stayputnik — только на верхней ступени и только одна), разделитель, нагрузка / капсула / зонд, маховики, остальное в порядке списка, `bottom_only` (Twin-Boar, Mammoth — только внизу нижней ступени).
- **Невалидно (`ERR_INVALID_DESIGN`)**:
  - кратность у стековых деталей;
  - одиночный радиальный двигатель или SRB рядом с жидкостным ядром;
  - две группы навесных ускорителей на одной ступени;
  - `top_only` не наверху, `bottom_only` не внизу;
  - больше 6 ступеней или 32 токенов в ступени.
- **Нагрузка `PAYLOAD_*`** в игре собирается так: капсула Mk1 (≥ 0.8 т) или зонд RC-001S плюс баки-балласт с запертым топливом (`payload_build`). Масса совпадает точно.

## 7. Ошибки, приоритеты, награда

| Код | Когда |
| :--- | :--- |
| `ERR_INVALID_DESIGN` | ответ модели не разбирается или не собирается в KSP |
| `ERR_BUDGET`, `ERR_MASS_LIMIT` | цена или стартовая масса выше ограничения миссии (полёт всё равно симулируется) |
| `ERR_LOW_TWR` | TWR < 1 на столе (или падение назад) |
| `ERR_NO_CONTROL` | кивок без подвеса, маховика и управляемых перьев |
| `ERR_AERO_FLIP` | угол атаки, который управление не удерживает |
| `ERR_ROLL_SPIN` | крен > 40 °/с дольше 1 с |
| `ERR_CRASH` | удар о землю, время вышло, не закончено скругление при оставшемся топливе |
| `ERR_DV_SHORT` | топливо кончилось до устойчивой орбиты |
| `ERR_ALT_MISMATCH`, `ERR_INC_MISMATCH` | орбита есть, но вне допуска (`max(2 км, 3 %)`, 1°) |
| `ERR_G_LIMIT` | выведен из употребления, остаётся только ради id токенизатора |

Приоритет `error_code`: невалидная конструкция → пред-полётное нарушение → первая авария → несовпадение орбиты. Все найденные нарушения перечислены в `violations`.  
*(Важно для обучения: `ERR_CRASH`, `ERR_ALT_MISMATCH`, `ERR_MASS_LIMIT`, `ERR_INVALID_DESIGN` входят в `SIM_EXTRA_ERROR_CODES` и пока **не** являются неделимыми токенами обученного 8K-токенизатора — до переобучения токенизатора они разбиваются на BPE-подтокены; подробнее в docs/08 §4.5.)*

Награда (`simulator.batch`, docs/07):

| Исход | Награда |
| :--- | :--- |
| Невалидный ответ | −3.0 |
| Не оторвалась от стола | −1.5 |
| Полетела и упала | от −1 до +1 по прогрессу (высота, горизонтальная скорость) |
| Орбита вне допуска | +2 минус штраф (не больше 1) |
| Успех | +10 плюс бонус эффективности (цена, масса) |
| Нарушение бюджета или массы | −2.5 сверху |
| Пол для любой валидной конструкции | −2.9 (всегда выше невалидного ответа) |

## 8. Сверка с игрой и экспорт

```bash
python scripts/ksp_calibration/extract_ksp_parts.py           # каталог и физика vs файлы игры: OK везде
python scripts/ksp_calibration/make_test_crafts.py --save default   # .craft всех тестовых ракет в сейв
python scripts/ksp_calibration/krpc_calibrate.py zoo           # на столе: масса, детали, стейджинг, аэро
python scripts/ksp_calibration/krpc_calibrate.py fleet --only KSPZOO_BOBCAT   # полёт и вердикт игры
```

Требования:
- KSP 1.12.5 с модом kRPC 0.8 и запущенным сервером;
- песочница (`default` или `песочница`); карьерный `Chill_zone` не трогать.

Установку ищет `demo.ksp_files.find_ksp_install()` (переменная `KSP_DIR` или стандартные пути Steam).

## 9. Честный список упрощений

- нет геометрии вдоль оси (центры масс и давления) и моментов инерции, ориентация кинематическая;
- нет нагрева, разрушений и динамики разделения ступеней;
- одна веха `ORBIT`, старт только с KSC.

Подробно и с найденными в игре расхождениями — в docs/09 и в отчёте о ходе работ.
