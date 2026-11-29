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

Нагенерить 100+ разных полётов руками внутри игры KSP заняло бы недели. Поэтому **99% логов генерирует наш быстрый Python-симулятор `kerbin_sim.py`** (примерно 50 000 уникальных полётов за 2–3 минуты на CPU!).

### Как устроен 3D-симулятор `kerbin_sim.py` (базовая схема)
Симулятор — это не тяжёлый 3D-движок с графикой, а цикл интегрирования уравнений движения в 3D (положение, 3D-скорость $\vec{v} = (v_x, v_y, v_z)$, ориентация: тангаж `Pitch`, курс/азимут `Heading`, крен `Roll`) с шагом `dt = 0.5–1.0 с`:

```python
# Константы Кербина
R_KERBIN = 600_000.0
G0 = 9.81
ATM_HEIGHT = 70_000.0

def simulate_ascent_3d(rocket, flight_plan):
    t, dt = 0.0, 1.0
    alt = 0.0
    vel_up, vel_hor = 0.0, 0.0
    heading = flight_plan.launch_azimuth_deg  # 90 = Восток (0° inc), 0 = Север (90° inc)
    pitch = 90.0
    roll_rate = 0.0
    logs = []

    while alt < 85_000 and t < 600:
        # 1. Плотность воздуха на текущей высоте
        rho = 1.225 * math.exp(-alt / 5600.0) if alt < ATM_HEIGHT else 0.0
        speed = math.hypot(vel_up, vel_hor)
        q_pressure = 0.5 * rho * (speed ** 2)
        drag_force = q_pressure * rocket.drag_coeff * rocket.area

        # 2. Проверки 3D-устойчивости (то, ради чего нам нужно честное 3D!)
        if not rocket.has_symmetric_fins and speed > 200 and rho > 0.01:
            roll_rate += 15.0 * dt
            if roll_rate > 40.0:
                return "ERR_ROLL_SPIN", logs  # Закрутило по крену из-за несимметрии!
        if q_pressure > 15_000 and pitch < 85 and not rocket.has_fins:
            return "ERR_AERO_FLIP", logs      # Срыв потока: центр давления выше центра масс!
        if pitch < 88 and not rocket.has_control_authority():
            return "ERR_NO_CONTROL", logs     # Нет ни Gimbal у двигателя, ни рулей / SAS!

        # 3. Тяга, расход топлива и сброс ступени
        throttle = flight_plan.get_throttle(alt, q_pressure)
        thrust = rocket.current_stage.get_thrust(rho) * throttle
        fuel_burned = (thrust / (rocket.current_stage.isp(rho) * G0)) * dt
        rocket.burn_fuel(fuel_burned)  # При выгорании — автосброс ступени

        # 4. Перегрузка G: только измеряется для телеметрии (в KSP предела перегрузки нет)
        g_load = (thrust - drag_force) / (rocket.total_mass * G0)
        logs.max_g = max(logs.max_g, g_load)

        # 5. Интегрирование ускорения и обновление высоты/скорости
        gravity = G0 * ((R_KERBIN / (R_KERBIN + alt)) ** 2)
        accel = (thrust - drag_force) / rocket.total_mass
        pitch = flight_plan.get_target_pitch(alt, speed)
        vel_up += (accel * math.sin(math.radians(pitch)) - gravity) * dt
        vel_hor += (accel * math.cos(math.radians(pitch))) * dt
        alt += vel_up * dt
        t += dt

        if int(t) % 5 == 0:
            logs.append(f"T+{int(t):03d}s: Alt={alt/1000:.1f}km, Vel={speed:.0f}m/s, Pitch={pitch:.0f}, RollRate={roll_rate:.1f}, Q={q_pressure/1000:.1f}kPa, G={g_load:.1f}")

    # Выше атмосферы (70+ км) орбита проверяется формулами Кеплера за микросекунду
    return check_orbit_3d(alt, vel_up, vel_hor, heading), logs
```

*Дополнительный источник реальных эталонных логов (для калибровки):* 20–50 полётов можно записать напрямую в игре KSP через встроенный `Flight Recorder` мода **MechJeb2** (кнопка Export to CSV), чтобы настроить коэффициенты трения и `drag_coeff` в нашем Python-симуляторе так, чтобы они совпадали с реальной игрой.

---

## 4. Как выглядит 1 пример в файле `long_context.jsonl`

```text
[FLIGHT_LOG #1408]
Mission: Target Orbit 85x85km, Inc=10.0 deg | Rocket: STG2(FLT400, TERRIER) + STG1(FLT800, SWIVEL, FINS_x4)
--- PHASE 1: ATMOSPHERIC ASCENT (Azimuth=80 deg) ---
T+000s: Alt=0.0km, Vel=0m/s, Pitch=90, RollRate=0.0, Q=0.0kPa, G=1.6, Stage=1
T+005s: Alt=0.2km, Vel=58m/s, Pitch=90, RollRate=0.0, Q=2.0kPa, G=1.7, Stage=1
... (подробные строки каждые 2-5 секунд: разворот на 7.5 км, прохождение Max-Q со сбросом тяги до 75%) ...
T+095s: Alt=38.4km, Vel=1140m/s, Pitch=32, RollRate=0.0, Q=0.4kPa, G=2.8 -> [STAGE_1_SEP]
T+155s: Alt=72.0km, Vel=1890m/s, Pitch=12, Q=0.0kPa, Ap=85.5km -> [MECO]
--- PHASE 2: ORBITAL COAST ---
[TIME WARP: 185 seconds coasting to Apoapsis at 85.5 km]
--- PHASE 3: CIRCULARIZATION BURN ---
T+340s: [BURN_START] Attitude=PROGRADE, dV_rem=520m/s, Stage=2
... (строки дожига в апоцентре) ...
T+372s: [BURN_END] Final Orbit: Ap=85.5km, Pe=84.9km, Inc=10.02 deg.
STATUS: ORBIT_SUCCESS.
```

---

## 5. Опциональное упрощение для быстрого MVP

Если на первом этапе мы хотим быстрее дойти до работающей орбитальной ракеты (как в примере с Connect Four на доске Miro), этот этап можно сделать коротким: обучать модель в контексте `2048` токенов на полётах длительностью до выхода на орбиту Кербина (~30–60 строк телеметрии на один полёт), без суточных межпланетных экспедиций — их легко добавить позже на следующем витке.

---

*Предыдущий шаг: [02_STAGE_2_MIDTRAIN.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/02_STAGE_2_MIDTRAIN.md)*  
*Следующий шаг: [04_STAGE_4_FORMAT_FOLLOWING.md](file:///Users/daniil.stankevych/Code/Hw/RLDL/model/docs/04_STAGE_4_FORMAT_FOLLOWING.md)*
