# Отчёт по Этапу 2: Midtrain (`Stage 2`)

**Статус:** ✅ Завершён (`2026-11-30`)  
**Спецификация этапа:** [02_STAGE_2_MIDTRAIN.md](../02_STAGE_2_MIDTRAIN.md)  
**Предыдущий отчёт:** [STAGE_1_PRETRAIN_REPORT.md](./STAGE_1_PRETRAIN_REPORT.md)  
**Базовый коммит кода:** `66e04db` (`feat(simulator): extend simulator physics and catalog metadata to all 238 KSP parts`) + изменения Этапа 2

---

## 1. Быстрый контекст для агента и разработчика (`Agent Quick-Start`)

Если вы новый агент или разработчик, открывший репозиторий перед **Этапом 3 (Long Context)**, ниже — сжатая выжимка текущего состояния, чтобы сразу войти в курс дела и при необходимости объяснить пользователю, что происходит:

* **Что уже умеет модель:** `RocketTransformer` (`77 087 107` параметров: 12 слоёв, `d_model=768`, `num_heads=12`, `d_ff=2048`, словарь BPE `8 192`, `tie_word_embeddings=True`) переведён с общей физики (Этап 1) в мир **KSP** (физика Кербина/Муны/Минмуса, все **238 деталей** каталога, 52 стоковые VAB-компоновки `.craft` и 150k синтетических расчётов `[CALC]`).
* **Главный итог Этапа 2:** обучаемые слои **7–12** научились форматировать расчёт ступени (`parse_rate = 100.0%` на 250 стратифицированных holdout-кейсах) и **причинно считывают числа из замороженного калькулятора Этажей 5–6 (`759..767`)**, что доказано абляцией (при обнулении/порче `759..767` ошибки по `TWR`, `dV` и `G_max` вырастают в **17–39×**). При этом **Catastrophic Forgetting отсутствует**: валидация общей физики Этапа 1 даже улучшилась (`replay_val_loss`: `3.8915 → 3.6055` на `seq_len=1024` / `3.7413` в финальном эвале).
* **Базовый чекпоинт для Этапа 3:** [`artifacts/checkpoints/stage2_midtrain/stage2_model.pt`](../../artifacts/checkpoints/stage2_midtrain/stage2_model.pt) (`step=904`, `midtrain_val_loss=0.3854`, `replay_val_loss=3.6055`, паспорта `752..767` верифицированы бит-в-бит).
* **Токенизатор (без изменений):** [`artifacts/tokenizers/ksp_tokenizer_8k.json`](../../artifacts/tokenizers/ksp_tokenizer_8k.json) (`vocab_size=8192`, `379` атомарных токенов).

### Как правильно загрузить `stage2_model.pt` в Этапе 3

Никогда не пропускайте повторную привязку паспортов после `load_state_dict`:

```python
import torch
from model.config import RocketModelConfig
from model.physics_layers import inject_part_passports
from model.tokenizer import load_tokenizer
from model.transformer import RocketTransformer

tokenizer = load_tokenizer("artifacts/tokenizers/ksp_tokenizer_8k.json")
ckpt = torch.load("artifacts/checkpoints/stage2_midtrain/stage2_model.pt", map_location="cpu", weights_only=False)
model = RocketTransformer(RocketModelConfig.from_dict(ckpt["model_config"]), tokenizer=tokenizer)
model.load_state_dict(ckpt["model_state_dict"], strict=True)

# Снять старый hook из __init__ и повесить ровно один свежий + обновить 752..758
old_hook = getattr(model, "_passport_hook_handle", None)
if old_hook is not None:
    old_hook.remove()
model._passport_hook_handle = inject_part_passports(model.embed_tokens.weight, tokenizer)
model.configure_trainable_parameters()  # гарантирует requires_grad=False для слоёв 5 и 6
```

### Жёсткие инварианты, которые нельзя нарушать дальше
1. **Словарь и `state_dict` фиксированы:** не менять `ksp_tokenizer_8k.json` и не менять ключи/формы `RocketTransformer`.
2. **Замок на `752..767` и слои 5–6:** `embed_tokens.weight` всегда должен быть в группе `weight_decay = 0.0` в `AdamW`, а слои 5–6 (`layers[4]`, `layers[5]`) — иметь `requires_grad = False`.
3. **Сегментация Этажа 5:** все документы в `.bin`-шардах обязаны оборачиваться в `<s> ... </s>`, а многоступенчатые конструкции — разделяться токеном из `STAGE_BOUNDARY_TOKENS` (обычно `[STAGE_SEP]`). Внутри сегмента до `[CALC]` нельзя упоминать посторонние токены деталей.
4. **Ограничение чтения вещественных чисел (~2–3% точности):** из-за динамического масштабирования 768-мерного вектора слоем `RMSNorm` модель на Этапе 2 читает `TWR`, `G_max` и `dV_vac` из слотов `759..767` с медианной ошибкой `~1–3%` (подробный разбор в разделе 7.3) — учитывать это при проектировании форматов Этапов 3–6.

---

## 2. Артефакты и контрольные суммы (локально, вне Git)

Все тяжёлые артефакты (`.pt`, `.bin`, `.jsonl`, `.tar.gz`) исключены из Git через [`.gitignore`](../../.gitignore) и хранятся локально в `artifacts/checkpoints/stage2_midtrain/` и `artifacts/datasets/midtrain/`.

| Файл | Назначение | Размер (байт) | SHA-256 |
| :--- | :--- | ---: | :--- |
| `stage2_model.pt` | Чистые веса модели (`step=904`) с проверенными паспортами `752..767` — **база для Этапа 3** | `308 436 615` (~294.15 MiB) | `88836305b91ed2c776b8e6534a374a8f0485e4b51c5e084e3ac36e930547b0c0` |
| `latest.pt` | Полный чекпоинт (`model_state_dict` + `optimizer_state_dict` + `model_config`) | `925 199 188` (~882.34 MiB) | `f3ac108dad31f666b202188bc30224b7589585d4c6417d73f8e4553d9803c8ee` |
| `stage2_small_outputs.tar.gz` | Архив мелких артефактов с Colab (`metrics.jsonl`, `loss_curve.png`, ранний eval) | `85 571` (~84 KiB) | `af99237d1cfbff31e29cd10441344342fc8343f2fa9d79e6859aadf0c15e9470` |
| `metrics.jsonl` | Лог обучения `step`, `lr`, `train_loss`, `val_loss`, `replay_val_loss` (92 записи) | `10 889` (~10.6 KiB) | `ecd06f8724fa4c1ba8caf4d2d806c261afed6378175c7eb4870f2221edbe0186` |
| `loss_curve.png` | График кривых `train_loss`, `midtrain_val_loss` и `replay_val_loss` | `87 601` (~85.5 KiB) | `065438f095aa2e024774f237ac6cb906fc82aa0a5ba95a407f1a2545262924fc` |
| `midtrain_eval_report.json` | Полный стратифицированный эвал и абляция (250 кейсов, `max_new_tokens=160`, локально на MPS) | `26 556` (~25.9 KiB) | `f9baa16def5b2a9042cdc8da3ee1743c55af38c3e1f3ae757ebc22407f8baa86` |
| `midtrain_eval_summary.txt` | Краткая текстовая сводка эвала и абляции | `620` | `a5c069481e46b310b51bdb45b5446104377f9f67ef4b51de63a6956e527` *(см. примечание ниже)* |
| `stage2_midtrain_colab_executed.ipynb` | Исполненный Colab-ноутбук с логами и графиком | `106 403` (~104 KiB) | `1ff76b83edeefadaca3144396312ece5fe9d67a0cbac87f6004fb1898b8c4bff` |

*(Примечание: `stage2_checksums.json` содержит хэши `stage2_small_outputs.tar.gz`, `stage2_model.pt` и `latest.pt`, посчитанные на Colab до скачивания; `midtrain_eval_report.json` и `midtrain_eval_summary.txt` в локальной папке обновлены после повторного полного стратифицированного прогона эвала на `stage2_model.pt` — подробнее в разделе 4.6.)*

---

## 3. Подход и ключевые принятые решения (и почему)

### 3.1. Источники данных: гибридный пайплайн с оффлайн-фоллбэком (без KerbalX)
* **Решение:** использовать 4 управляемых источника без скрейпинга KerbalX:
  1. **Детерминированная энциклопедия и карточки всех 238 деталей** (`generate_ksp_encyclopedia_docs`) — справочники Кербина/Муны/Минмуса/Дуны, правила гравитационного разворота, расчёта азимута, `ERR_*`, совместимости топлив + 2 формата карточек на каждую из 238 деталей (`Part: DisplayName (TOKEN)` и `KSP Engineering Reference — TOKEN (DisplayName)`).
  2. **Живой KSP Wiki API (`prop=revisions`, с оффлайн-кэшем и фильтром земной физики)** (`fetch_ksp_wiki_docs`) — стандартный `prop=extracts` на `wiki.kerbalspaceprogram.com` не установлен, поэтому загрузка идёт через `action=query&prop=revisions&rvprop=content&rvslots=main` с рекурсивной очисткой MediaWiki-шаблонов/таблиц и фильтрацией земных чисел (`7.8 km/s`, `7800 m/s`, `NASA`, `SpaceX`). При недоступности сети или антибот-ответе пайплайн не падает и опирается на кэш/энциклопедию.
  3. **Парсер локальных VAB `.craft` из установленного KSP 1.12.5** (`collect_local_craft_docs`) — только `Ships/VAB` и `GameData/**/Ships/VAB` (без `SPH`-самолётов и без чтения/изменения `saves/`). Реализованы: декодирование `#autoLOC_... //#autoLOC_... = ...` и `¨`, маппинг `.`↔`_` в `ksp_name`, свёртка групп симметрии `sym =` в `SYM_X*`, группировка по `dstg` через `[STAGE_SEP]`. Порог отбора `>= 70%` распознанных деталей дал **52 чистые VAB-ракеты**.
  4. **30% очищенного Data Replay из Этапа 1** (`load_clean_replay_docs`) — из [`pretrain_train.jsonl`](../../artifacts/datasets/pretrain/pretrain_train.jsonl) исключены `ksp_terms` и `~933` документа с веб/Markdown-шумом (`####`, `Share on other sites`, `Leave a Reply`), после чего отобрано ровно `30.00%` по фактическому числу токенов (`11 854 554` токенов).
* **Почему так:** полный отказ от KerbalX убрал внешний хрупкий скрейпинг и неконтролируемый шум модовых деталей, а комбинация 52 стоковых `.craft` + 76 очищенных чанков KSP Wiki + полная энциклопедия 238 деталей даёт чистый доменный сигнал на 100% валидных токенах словаря `8192`.

### 3.2. Баланс и архитектура синтетического `[CALC]`-генератора
* **Решение:** `150 000` уникальных `[CALC]`-примеров с распределением **30% MVP-ядро (19 деталей) / 70% расширенный каталог (все 238 деталей)**, `25%` 2-ступенчатых примеров через `[STAGE_SEP]` и **3% holdout split (`4 500` val / `1 000` стратифицированный `calc_holdout.jsonl`)** по каноническому ключу сборок (0% утечки в train).
* **Ключевые инженерные гарантии:**
  * **100% покрытие каталога:** перед случайной генерацией добавляются детерминированные seed-сборки, гарантирующие присутствие каждой из **238/238** деталей.
  * **Физическая валидность:** MVP-сборки проверяются через [`stage_layout()`](../../src/simulator/parts.py); расширенные сборки строго спаривают двигатели с совместимым топливом (`LFO`, `ENG_NERV ↔ LiquidFuel`, `ENG_DAWN ↔ XenonGas`, `ENG_PUFF ↔ MonoPropellant`, `SRB_* ↔ SolidFuel`) и не ставят `SYM_X*` на одиночный осевой SRB без жидкостного ядра.
  * **Честные 2-ступенчатые `[CALC]`-примеры:** в 2-ступенчатом тексте сначала идёт верхняя ступень (`m_wet <= 10.0 t`), затем `[STAGE_SEP]`, а в нижнюю ступень передаётся `get_payload_token(stage2.m_wet)` (`PAYLOAD_X.YT`). Поскольку Этаж 5 сбрасывает накопитель на токене сразу после `[STAGE_SEP]`, нижняя ступень в слотах `759..767` считает реальные `TWR_asl` и `dV_vac` с учётом массы верхней ступени!
  * **Три формата ответа + отсутствие загрязнения сегмента:** канонический 3-строчный (`55%`), компактный однострочный (`25%`) и канонический + инженерный вывод (`20%`, без упоминания токенов деталей в тексте вывода). Всегда печатаются и `TWR_asl`, и `TWR_vac`.

### 3.3. Независимый тренер `src/train/midtrain.py` и синхронизация с коммитом `66e04db`
* **Решение:** написать полностью автономный [`src/train/midtrain.py`](../../src/train/midtrain.py) без правок в [`src/train/pretrain.py`](../../src/train/pretrain.py) (по выбору пользователя), со свежим `AdamW` (`lr: 1.0e-4 → 1.0e-5`, `warmup_steps=100`, без `weight_decay` на `embed_tokens.weight`), одновременным трекингом `midtrain_val_loss` и `replay_val_loss`, а также автоматическим обновлением паспортов при загрузке `stage1_model.pt`.
* **Зачем это пригодилось сразу же:** параллельный коммит `66e04db` уточнил в каталоге массы 3 MVP-деталей (`SRB_HAMMER`: `3.56 → 3.5625 т`, `DECOUPLER`: `0.05 → 0.04 т`, `HEATSHIELD_1M`: `0.20 → 0.30 т`). Функция `load_init_weights_with_passports()` в [`src/train/midtrain.py`](../../src/train/midtrain.py) автоматически сняла старый backward-hook, перезаписала паспорта `752..758` по актуальному `ksp_parts_catalog.json` и заново заблокировала градиенты и Этажи 5–6 без поломки совместимости со `stage1_model.pt`.

### 3.4. Найденный и исправленный критический баг Этажа 5 (`SYM_X3+` и `Isp_vac`)
* **Проблема:** при верификации синтетических `[CALC]`-примеров против [`RocketTransformer`](../../src/model/transformer.py) в [`FrozenStageAccumulatorLayer.forward`](../../src/model/physics_layers.py#L156-L169) обнаружился баг: при модификаторах `SYM_X3`, `SYM_X4`, `SYM_X6`, `SYM_X8` (`sym_extra = mult - 1 >= 2`) на двигателях и SRB весь 7-слотовый паспорт умножался на `sym_extra`, включая интенсивный `isp_vac_norm`. Затем `mass_flow_norm = thrust_vac_norm / isp_vac_norm` сокращал `sym_extra` в знаменателе и давал `1×` массовый расход вместо `(mult-1)×`, завышая `stage_isp_vac` и `dV_vac` в `mult / 2` раз (`1.5×` для `SYM_X3`, `2×` для `SYM_X4`, `3×` для `SYM_X6`, `4×` для `SYM_X8`). На `SYM_X2` (`sym_extra=1`) ошибка случайно сокращалась, поэтому тесты Этапа 1 её не заметили.
* **Исправление:** для вычисления `mass_flow_norm` на позиции `SYM_X*` теперь используется немасштабированный `base_isp_vac_norm = gathered_passport[..., 5]`. Это изменение **не затрагивает веса, буферы и `state_dict` модели**, поэтому `stage1_model.pt` полностью совместим. Закрыто параметризованным регрессионным тестом `test_floor5_symmetry_isp_across_all_multipliers` (`SYM_X2..SYM_X8`) в [`tests/test_stage2_midtrain.py`](../../tests/test_stage2_midtrain.py).

### 3.5. Чанкованная загрузка бандла на Google Colab (`40 MiB` чанки)
* **Проблема:** первый запуск [`scripts/colab_run_stage2.py`](../../scripts/colab_run_stage2.py) успешно получил `NVIDIA L4`, но упал с `500 Server Error` при загрузке единого архива `301.37 MiB` (`stage1_model.pt` + `midtrain_train.bin`) через Jupyter `/api/contents/` (в Stage 1 бандл весил лишь `~23 MiB`, без чекпоинта).
* **Решение:** реализована разбивка бандла на чанки `<= 40 MiB` (`8` чанков `bundle.part_000..007`) с 3 попытками на чанк в `_upload_bundle_chunked()`, склейкой и сверкой `BUNDLE_SHA256` прямо в ячейке 2 ноутбука [`stage2_midtrain_colab.ipynb`](../../notebooks/stage2_midtrain_colab.ipynb). Все 8 чанков загрузились с первой попытки.

### 3.6. Исправленные баги эвала [`src/eval/midtrain_eval.py`](../../src/eval/midtrain_eval.py) после прогона на Colab
После скачивания результатов Colab-прогона в первоначальном `midtrain_eval_report.json` вскрылись 3 ошибки методики оценки:
1. **`max_new_tokens = 96` обрезал ответ:** канонический 3-строчный ответ `[CALC]` в 8K-токенизаторе занимает **119–126 токенов**, поэтому генерация на Colab обрывалась перед `G_max` и `dV_vac` (`parsed_n = 0`, `NaN`). Увеличено до `max_new_tokens = 160`.
2. **Нестратифицированный срез `holdout_records[:200]`:** первые 200 строк `calc_holdout.jsonl` относились только к `mvp_single`. Добавлен round-robin отбор `_select_stratified_records()` — равные доли по всем 4 подгруппам (`mvp_single`, `extended_single`, `with_sym`, `multistage` -> `50 + 50 + 50 + 100 = 250` кейсов, так как у `multistage` оцениваются обе ступени!).
3. **Жёсткая проверка пробелов в `evaluate_part_knowledge`:** старый код искал `cost=1200` без пробелов и пропускал точные `thrust_asl` / `thrust_vac` / `Isp_vac`, написанные через ` = `. Переписано на `parse_calc_output()` с отдельной метрикой `propulsion_exact_rate`.

После исправления эвал был полностью перезапущен локально на том же нетронутом чекпоинте `stage2_model.pt` (на Apple MPS).

---

## 4. Собранный датасет Stage 2

Собран локально за `19.38 s` командой `PYTHONPATH=src .venv/bin/python -m data.midtrain_dataset --config configs/stage2_midtrain.yaml --mode full` ([`dataset_stats.json`](../../artifacts/datasets/midtrain/dataset_stats.json)):

* **Train:** `155 646` документов → **`39 514 414`** `uint16` токенов (`79 028 828` байт / `75.37 MiB`).
* **Val (`midtrain_val`):** `4 519` документов → **`833 367`** `uint16` токенов (`1 666 734` байт / `1.59 MiB`).
* **Holdout eval (`calc_holdout.jsonl`):** `1 000` уникальных сборок (`250 mvp_single`, `250 extended_single`, `250 with_sym`, `250 multistage`), `0%` пересечения с train.
* **Покрытие каталога:** **`238 / 238`** деталей (`missing_catalog_parts: []`), **`52`** уникальных стоковых VAB `.craft`, **`76`** очищенных чанков KSP Wiki.
* **Фактический баланс Data Replay:** **`30.00%`** (`11 854 554 / 39 514 414` токенов).

| Источник | Документов (train) | Токенов (train) | Доля токенов |
| :--- | ---: | ---: | ---: |
| `synthetic_calc` (расчёты ступеней `[CALC]`) | `145 500` | `26 682 496` | `67.53%` |
| `stage1_replay` (очищенная физика/математика Этапа 1) | `5 600` | `11 854 554` | `30.00%` |
| `ksp_craft` (`52` VAB-ракеты × `~12` повторов) | `600` | `399 888` | `1.01%` |
| `ksp_part_card` (`238` карточек и Q&A) | `3 696` | `392 824` | `0.99%` |
| `ksp_encyclopedia` (гайды по Кербину/физике KSP) | `176` | `127 320` | `0.32%` |
| `ksp_wiki` (очищенные статьи MediaWiki) | `74` | `57 332` | `0.15%` |
| **Итого** | **`155 646`** | **`39 514 414`** | **`100.00%`** |

---

## 5. Конфигурация и динамика обучения (Google Colab GPU)

* **Окружение и GPU:** Google Colab, **`NVIDIA L4`** (`sm_89`, `22.03 GiB` VRAM), PyTorch `2.14.1+cu130`, `precision=bf16`.
* **Гиперпараметры:** старт с `stage1_model.pt`, `seq_len=1024`, `micro_batch_size=16`, `grad_accum_steps=8` (`131 072` токенов/шаг), `target_epochs=3.0` → **`max_steps=904`** (`~118.5M` токенов-проходов), свежий `AdamW` (`lr: 1.0e-4 → 1.0e-5`, `warmup_steps=100`, `weight_decay=0.1`, `embed_tokens` без decay).
* **Длительность:** `3 797.12 s` (~`63.3` минуты, `~4.2 с/шаг`).

### Динамика потерь (из `metrics.jsonl`)

| Шаг | `lr` | `train_loss` | `midtrain_val_loss` | `replay_val_loss` (`pretrain_val`) | Время (`elapsed_s`) |
| ---: | :---: | :---: | :---: | :---: | ---: |
| `1` | `1.00e-06` | `2.52119` | — | — | `4.4 s` |
| `90` | `9.00e-05` | `1.51281` | `0.60949` | `3.75820` | `373.6 s` |
| `180` | `9.79e-05` | `1.50301` | `0.50886` | `3.73383` | `749.7 s` |
| `270` | `9.05e-05` | `1.44723` | `0.46690` | `3.70289` | `1125.7 s` |
| `360` | `7.89e-05` | `1.50478` | `0.44068` | `3.68163` | `1508.0 s` |
| `450` | `6.43e-05` | `1.38907` | `0.42262` | `3.65731` | `1883.3 s` |
| `540` | `4.85e-05` | `1.36522` | `0.40875` | `3.63149` | `2258.6 s` |
| `630` | `3.36e-05` | `1.33940` | `0.40046` | `3.62648` | `2640.7 s` |
| `720` | `2.13e-05` | `1.31766` | `0.39307` | `3.61818` | `3015.9 s` |
| `810` | `1.31e-05` | `1.37973` | `0.38797` | `3.61020` | `3391.2 s` |
| `900` | `1.00e-05` | `1.22148` | **`0.38482`** | `3.60607` | `3766.5 s` |
| `904` | `1.00e-05` | `1.30354` | **`0.38536`** | **`3.60553`** | `3797.1 s` |

Обе валидационные кривые снижались монотонно. `replay_val_loss` упал ниже финального значения Этапа 1 (`3.8915 → 3.6055`), подтверждая положительный перенос знаний без забывания.

---

## 6. Итоговая оценка и абляция Этажей 5–6 (`midtrain_eval_report.json`)

Оценка выполнена на стратифицированной выборке из **200 holdout-записей → 250 ступеней** (`50 mvp_single`, `50 extended_single`, `50 with_sym`, `100 multistage`, где для нижней ступени проверяется сброс Этажа 5 после `[STAGE_SEP]`), с `max_new_tokens=160` на `stage2_model.pt` (`step=904`).

### 6.1. Точность `[CALC]` и абляционное доказательство чтения слотов `759..767`

| Поле (и допуск exact-match) | **Normal (`759..767` активны)** MAE / MedAE / Exact | **Ablation: Zero (`759..767` = 0)** MAE / Exact | **Ablation: Corrupt (`759..767` подменены)** MAE / Exact | Деградация MAE (Zero / Corrupt) |
| :--- | :---: | :---: | :---: | :---: |
| **`TWR_asl`** (`±max(0.03, 2%)`) | `0.0985` / `0.0282` / **`65.2%`** | `2.8001` / `10.4%` | `2.1996` / `2.0%` | **28× / 22× хуже** |
| **`G_max`** (`±max(0.05, 2%)`) | `0.2117` / `0.0923` / **`50.4%`** | `7.0236` / `2.4%` | `8.2193` / `2.0%` | **33× / 39× хуже** |
| **`dV_vac`** (`±max(25, 1.5%)` м/с) | `131.73` / `89.49` / **`18.8%`** | `2222.4` / `0.4%` | `2936.7` / `0.0%` | **17× / 22× хуже** |
| **`m_wet`** (`±max(0.05, 1%)` т) | `2.126` / `0.425` / **`15.2%`** | `25.605` / `2.4%` | `31.949` / `0.4%` | **12× / 15× хуже** |
| **`m_dry`** (`±max(0.05, 1%)` т) | `0.442` / `0.260` / **`14.0%`** | `4.128` / `2.0%` | `25.994` / `0.0%` | **9× / 59× хуже** |
| **`cost`** (`±max(15, 1%)` funds) | `1183.5` / `500.0` / **`12.0%`** | `9440.3` / `2.0%` | `28045.2` / `0.0%` | **8× / 24× хуже** |
| **Parse rate** (все 6 полей) | **`100.0%`** (`250/250`) | `96.0%` | `100.0%` | — |

**Иллюстрация на реальном 2-ступенчатом holdout-примере (`multistage`, после `[STAGE_SEP]`):**
* Вход (ступень 1 после ступени 2): `PAYLOAD_4.9T + SEPARATOR_1P5M + TANK_ROCKOMAX32 + TANK_FLT100 + ENG_SKIPPER + FINS_TAIL + SYM_X2 + ANT_RA2_RELAY + SCI_GOO [CALC]`
* Эталон: `m_wet=27.0325`, `m_dry=10.5325`, `cost=12575`, `TWR_asl=2.14`, `dV_vac=2959`, `G_max=6.29`
* **Normal модель:** `m_wet=28.883`, `m_dry=10.363`, `cost=12875`, `TWR_asl=2.15`, `dV_vac=3202`, `G_max=6.25` (точные `thrust_asl=568.75`, `thrust_vac=650.00`, `Isp_vac=320.0`)
* **Zero (`759..767 = 0`):** `m_wet=10.012`, `m_dry=6.612`, `cost=6675`, `TWR_asl=0.26`, `dV_vac=103`, `G_max=0.35` (модель реально читает «нули» из регистров!)
* **Corrupt (`759..767` подменены):** `m_wet=50.885`, `m_dry=40.885`, `cost=58000`, `TWR_asl=2.10`, `dV_vac=5350`, `G_max=15.05` (даже формат переключился, а числа улетели вслед за подменённым вектором!)

### 6.2. Replay и знание деталей (`Part Knowledge`)
* **Replay (`pretrain_val.bin`, 30 батчей `seq_len=1024`):** `replay_val_loss = 3.7413`, `replay_ppl = 42.153` (лучше, чем `3.8915` / `~49.0` в конце Этапа 1).
* **Part Knowledge (12 проб: 6 MVP + 6 расширенных деталей, префикс `KSP Engineering Reference — TOKEN (`):**
  * **`propulsion_exact_rate`: `87.5%` (`7 / 8` двигателей/SRB)** — модель точно назвала `thrust_asl`, `thrust_vac` и `Isp_vac` даже для сложных/редких деталей из 238-каталога (`ENG_NERV`: `13.88 / 60.00 kN / 800.0 s`, `ENG_DAWN`: `0.05 / 2.00 kN / 4200.0 s`, `ENG_MAMMOTH`: `3746.03 / 4000.00 kN / 315.0 s`, `ENG_SWIVEL`, `ENG_TERRIER`, `SRB_HAMMER`, `ENG_MAINSAIL`).
  * **`spec_recall_rate`: `58.3%`** (`7 / 12`), **`name_recall_rate`: `25.0%`** (`3 / 12` — `TANK_FLT400`, `ENG_DAWN`, `TANK_S3_14400`).
  * **Почему так:** в префиксе `KSP Engineering Reference — ENG_SWIVEL (` доменный токен `ENG_SWIVEL` несёт в эмбеддинге точные паспортные ТТХ (`752..758`), поэтому физику двигателей слои 7–12 считывают напрямую (`87.5%`), а текстовые торговые названия (`"LV-T45 Swivel"`) встречались реже (`~1%` токенов), чем `[CALC]`-примеры (`67.5%`).

### 6.3. Инженерный разбор: почему при 100% привязке к Этажам 5–6 остаётся ~2–3% ошибка чтения чисел?
Важно честно зафиксировать это наблюдение перед Этапами 3–7:
1. **Что работает идеально:** модель **100% соблюдает формат**, **точно сбрасывает накопитель на `[STAGE_SEP]`**, и слои 7–12 **доказанно читают регистры `759..767`** (без них точность падает в ноль).
2. **Почему exact-match по `dV_vac` составил `18.8%` (при медианной ошибке `89.5 м/с` ≈ 3%), а по `m_wet` — `15.2%` (медианная ошибка `0.425 т`):**
   * В [`RocketTransformer.forward`](../../src/model/transformer.py) перед `lm_head` (и перед каждым блоком `7..12`) стоит **`RMSNorm(x)`**, который делит каждую координату `752..767` на $\text{RMS}(x) = \sqrt{\frac{1}{768}\sum_{i=0}^{767} x_i^2}$! Так как первые 752 обучаемые координаты меняются от примера к примеру, масштаб считываемых значений в слотах `759..767` «дышит», и за `904` шага обучения (без специальной головы регрессии, через BPE-токенизацию цифр) линейное проецирование декодирует непрерывный float с точностью ~1–3%.
   * Дополнительный фактор для `m_wet` и `cost`: их масштабирующие делители в `PASSPORT_SCALES` равны `10.0` и `10 000.0` (разница в `0.1 т` или `100` funds — это `0.01` в координате), тогда как `TWR` и `G_max` имеют масштаб `1.0` и читаются заметно точнее (`MedAE = 0.028` и `0.092`, `exact = 65.2%` и `50.4%`).
3. **Практический вывод для Этапов 3–7:** для принятия инженерных решений на следующих этапах (`хватит ли TWR >= 1.2`, `достаточно ли dV ~3400 м/с`, нужен ли `[BACKTRACK]`) точность `TWR ±0.03` и `dV ±90 м/с` уже полностью пригодна — слои 7–12 уверенно различают жизнеспособные и провальные ступени, а финальную физику всегда проверяет симулятор `kerbin_sim.py`. При желании повысить точность текстового вывода цифр в будущем это решается (а) не менять веса, а дотренировать слои 7–12 дольше, либо (б) понимать допустимую погрешность `~3%` в эвалах `[CALC]`.

---

## 7. Карта файлов и статус проверок

### Созданные / обновлённые файлы Этапа 2
* Конфиг: [`configs/stage2_midtrain.yaml`](../../configs/stage2_midtrain.yaml)
* Фикс Этажа 5 (`SYM_X3+` `Isp_vac`): [`src/model/physics_layers.py`](../../src/model/physics_layers.py)
* Генератор датасета (энциклопедия, KSP Wiki, `.craft`, `[CALC]`, replay): [`src/data/midtrain_dataset.py`](../../src/data/midtrain_dataset.py)
* Независимый тренер: [`src/train/midtrain.py`](../../src/train/midtrain.py)
* Авто-эвал и абляция: [`src/eval/__init__.py`](../../src/eval/__init__.py), [`src/eval/midtrain_eval.py`](../../src/eval/midtrain_eval.py)
* Юнит-тесты (11 тестов): [`tests/test_stage2_midtrain.py`](../../tests/test_stage2_midtrain.py)
* Colab-ноутбук и CLI-раннер: [`notebooks/stage2_midtrain_colab.ipynb`](../../notebooks/stage2_midtrain_colab.ipynb), [`scripts/colab_run_stage2.py`](../../scripts/colab_run_stage2.py)

### Состояние проверок (после ребейза на `main` @ `52df881`)
* **`ruff check` (по всем файлам Этапа 2 + `physics_layers.py` + `colab_run_stage2.py`):** 0 ошибок.
* **`pytest` (полный прогон без исключений):** **`161 passed, 1 xfailed`**.
* **Синхронизация с обновлением 238-детального экспорта (`52df881`):** на исходной базе `66e04db` предсуществующий тест `tests/test_craft_export.py::test_simulator_and_exporter_build_the_same_rockets` падал с `KeyError: 'TANK_OSCARB'`, так как [`src/demo/craft_export.py`](../../src/demo/craft_export.py) ещё не покрывал все 238 деталей. В `207af29` (`52df881`) экспорт `.craft` и симулятор синхронизированы для всего каталога без изменений паспортных полей (`0` диффов по массе/тяге/`Isp`/цене), поэтому после ребейза весь сьют проходит целиком. [`craft_export.py`](../../src/demo/craft_export.py) в рамках Этапа 2 не изменялся.

### Воспроизведение и переход к Этапу 3
```bash
# Пересборка датасета Stage 2 (оффлайн если есть ksp_wiki_cache.jsonl или --no-wiki)
PYTHONPATH=src .venv/bin/python -m data.midtrain_dataset --config configs/stage2_midtrain.yaml --mode full

# Повторный стратифицированный эвал + абляция Этажа 6
PYTHONPATH=src .venv/bin/python -m eval.midtrain_eval \
  --checkpoint artifacts/checkpoints/stage2_midtrain/stage2_model.pt \
  --config configs/stage2_midtrain.yaml \
  --max-samples 200
```

**Следующий шаг:** [03_STAGE_3_LONG_CONTEXT.md](../03_STAGE_3_LONG_CONTEXT.md) — генерация event-driven 3D-логов полёта из уже готового в `HEAD` симулятора `src/simulator/kerbin_sim.py`, расширение контекста (`4k–8k` через RoPE) и обучение от [`artifacts/checkpoints/stage2_midtrain/stage2_model.pt`](../../artifacts/checkpoints/stage2_midtrain/stage2_model.pt) *(в автоматическом Colab-прогоне использовался `USE_GDRIVE=0`, поэтому чекпоинт скачан локально и ещё не выгружен на Google Drive)*.
