# Отчёт по Этапу 1: Pretrain (`Stage 1`)

**Статус:** ✅ Завершён (`2026-11-29`)  
**Спецификация этапа:** [01_STAGE_1_PRETRAIN.md](../01_STAGE_1_PRETRAIN.md)

---

## 1. Чекпоинты и артефакты (Google Drive)

Веса модели (`.pt`), бинарные шарды (`.bin`) и сырые датасеты (`.jsonl`) исключены из Git через [`.gitignore`](../../.gitignore) и не загружаются на GitHub.

* **Папка Google Drive с чекпоинтами Этапа 1:** https://drive.google.com/drive/folders/1i6Rrrnfi93QeZv99NglGM_6GvxCJ9rST?usp=sharing
* **Целевая локальная директория для скачивания:** `artifacts/checkpoints/stage1_pretrain/` (соответствует `training.checkpoint_dir` в [`configs/stage1_pretrain.yaml`](../../configs/stage1_pretrain.yaml)).

### Состав и контрольные суммы (из `stage1_checksums.json`)

| Файл | Назначение | Размер (байт) | SHA-256 |
| :--- | :--- | ---: | :--- |
| `stage1_model.pt` | Чистые веса модели (`step=623`, `val_loss=3.8915`) с восстановленными паспортами `752..767` — **база для Этапа 2** | `308 435 143` (~294 MiB) | `f32bd3d594af89dea207e4a9a6936e9254030a2080c426c8fba2d68c47ffd006` |
| `latest.pt` | Полный чекпоинт (`model_state_dict` + `optimizer_state_dict` + `model_config`) | `925 194 900` (~882 MiB) | `3c6ab8bd615d7934c43fcd2529b982ea91a36be463cc15743d30a5d6b78a9386` |
| `metrics.jsonl` | Пошаговый лог `train_loss`, `val_loss`, `lr`, `elapsed_s` (72 записи) | `6 730` (~6.6 KiB) | `2653c3481b7fc9dbdd595ba629a8a4d318ddc46b4f6eef17459517c5bebd905e` |
| `loss_curve.png` | График обучения (`train_loss` и `val_loss`) | `69 431` (~68 KiB) | `f21137e00044ff5057809723848a93ff3599c2b837c098277ab63b89ce5312aa` |
| `generation_samples.txt` | Проверка Этажей 5–6 и 3 примера генерации | `1 275` (~1.2 KiB) | `c51cc5ef37de61e5e064a32cef6a569fd7aa4b678d6c481a70ce2c24d01d7721` |
| `stage1_checksums.json` | Манифест размеров и SHA-256 всех артефактов | `734` | — |

---

## 2. Что было проделано на Этапе 1

### 2.1. Расширенный каталог деталей и 8K BPE-токенизатор
* Каталог деталей в [`src/simulator/ksp_parts_catalog.json`](../../src/simulator/ksp_parts_catalog.json), [`src/simulator/parts.py`](../../src/simulator/parts.py) и [`docs/08_PARTS_AND_CONSTANTS_REFERENCE.md`](../08_PARTS_AND_CONSTANTS_REFERENCE.md) расширен до **238 ракетных и спутниковых деталей** (с сохранением всех 19 базовых MVP-токенов), **6** модификаторов симметрии (`SYM_X1..SYM_X8`) и **100** дискретных токенов полезной нагрузки (`PAYLOAD_0.1T..PAYLOAD_10.0T`).
* Обучен и проверен кастомный Byte-Level BPE-токенизатор в [`src/model/tokenizer.py`](../../src/model/tokenizer.py) (`artifacts/tokenizers/ksp_tokenizer_8k.json`): `vocab_size = 8 192`, **`379`** неделимых атомарных спец- и доменных токенов (`4` core + `375` доменных/деталей/нагрузок).

### 2.2. Очистка и сборка претрейн-корпуса (`medium`)
* В [`src/data/pretrain_dataset.py`](../../src/data/pretrain_dataset.py) и [`configs/stage1_pretrain.yaml`](../../configs/stage1_pretrain.yaml) усилена фильтрация от веб-мусора:
  * добавлены обязательные якорные термины (`anchor_keywords`), чёрные списки нерелевантных тем (`exclude_keywords`), фильтр веб/вики-шаблонов (`BOILERPLATE_PATTERN` и табличный спам `||`);
  * убрано ослабление `min_keyword_hits: 1` в режиме `medium` (установлено `3` для `fineweb_edu` и `open_web_math`, `2` для `wikipedia`);
  * жёсткий список из 2 Parquet-файлов заменён на динамический `parquet_glob` по всем шардам источников;
  * блок `ksp_terms` внутри `pretrain_train.jsonl` / `pretrain_val.jsonl` обновлён под все **`238/238`** деталей (`271` секция × `10` повторов), после чего данные упакованы в плоские `uint16` `.bin`-шарды.

**Итоговые метрики собранного датасета (`mode: medium`):**
* **Всего документов:** `12 184` (`11 585` train / `599` val), **`70.05 MB`** (`70 051 343` байт) чистого HF-текста + `ksp_terms`:
  * `HuggingFaceFW/fineweb-edu`: просканировано `350 000` → отобрано `3 833` (`22.85 MB`)
  * `wikimedia/wikipedia`: просканировано `300 000` → отобрано `321` (`2.18 MB`)
  * `open-web-math/open-web-math`: просканировано `55 890` → отобрано `5 320` (`45.01 MB`)
  * `ksp_terms`: `2 710` документов (`271` секция × `10`)
* **Токены в `.bin`-шардах:**
  * `pretrain_train.bin`: **`20 424 471`** `uint16` токенов (`40 848 942` байт)
  * `pretrain_val.bin`: **`1 115 552`** `uint16` токенов (`2 231 104` байт)

### 2.3. Архитектура модели, трейн-пайплайн и тесты
* Реализована архитектура [`RocketTransformer`](../../src/model/transformer.py) ([`RocketModelConfig`](../../src/model/config.py)) + замороженные физические слои [`physics_layers.py`](../../src/model/physics_layers.py):
  * 12 слоёв (`d_model=768`, `num_heads=12`, `d_ff=2048`, `RoPE`, `RMSNorm`, `SwiGLU`, `tie_word_embeddings=True`);
  * **Всего параметров:** **`77 087 107`** (`77 086 464` обучаемых + `643` замороженных в Этажах 5–6; слоты `752..767` защищены маской на residual stream и gradient-hook в эмбеддингах).
* В [`src/train/pretrain.py`](../../src/train/pretrain.py) добавлена поддержка нативного `fp16` + `TF32` на GPU с compute capability `< 8.0` (Turing / Tesla T4) и `bf16` на Ampere/Ada/Hopper (`>= 8.0`).
* Подготовлены ноутбук [`notebooks/stage1_pretrain_colab.ipynb`](../../notebooks/stage1_pretrain_colab.ipynb) и CLI-раннер [`scripts/colab_run_stage1.py`](../../scripts/colab_run_stage1.py) для автоматического подбора GPU и скачивания чекпоинтов с проверкой SHA-256.
* Все **13/13** юнит-тестов в [`tests/test_pretrain_prep.py`](../../tests/test_pretrain_prep.py) и [`tests/test_stage1_model_and_train.py`](../../tests/test_stage1_model_and_train.py) проходят.

---

## 3. Конфигурация и результаты обучения (Google Colab)

* **Окружение и GPU:** Google Colab, `Tesla T4` (`sm_75`, `14.56 GiB` VRAM), PyTorch `2.14.1+cu130`, `precision=fp16`.
* **Гиперпараметры:** `seq_len=1024`, `micro_batch_size=8`, `grad_accum_steps=16` (`131 072` токенов/шаг), `max_steps=623` (4 эпохи ≈ `81.7M` токенов-проходов), `AdamW` (`lr: 3.0e-4 → 3.0e-5`, `warmup_steps=200`, `weight_decay=0.1`).
* **Время и расход:** `4 195.5 s` (~`70` минут); расход Colab составил ~`3.7` compute units (остаток: `535.73`, активных сессий `0`).

### Динамика `train_loss` и `val_loss` (по `metrics.jsonl`)

| Шаг | `lr` | `train_loss` | `val_loss` | Время (`elapsed_s`) |
| ---: | :---: | :---: | :---: | ---: |
| `1` | `1.50e-06` | `9.1377` | — | `7.0 s` |
| `62` | `9.30e-05` | `6.8551` | `7.0579` | `395.0 s` |
| `124` | `1.86e-04` | `5.6564` | `5.9696` | `804.4 s` |
| `186` | `2.79e-04` | `5.1129` | `5.2269` | `1232.0 s` |
| `248` | `2.92e-04` | `4.2628` | `4.7173` | `1643.1 s` |
| `310` | `2.58e-04` | `4.2312` | `4.4025` | `2056.8 s` |
| `372` | `2.05e-04` | `3.8793` | `4.1921` | `2484.3 s` |
| `434` | `1.44e-04` | `3.6568` | `4.0584` | `2898.2 s` |
| `496` | `8.65e-05` | `3.6387` | `3.9738` | `3328.9 s` |
| `558` | `4.59e-05` | `3.4947` | `3.9206` | `3742.3 s` |
| `620` | `3.01e-05` | `3.4879` | `3.8927` | `4155.9 s` |
| `623` | `3.00e-05` | **`3.4835`** | **`3.8915`** | `4195.5 s` |

`val_loss` снижался монотонно на всём протяжении обучения без переобучения (перплексия на валидации: $\exp(3.8915) \approx 49.0$ против `~8192` на старте).

---

## 4. Проверка физики, выявленные нюансы и TODO перед Этапом 2

1. **Проверка Этажей 5–6 (замороженный калькулятор):**
   * На контрольной сборке `DECOUPLER + TANK_FLT800 + ENG_SWIVEL + FINS_BASIC + SYM_X4 [CALC]` после восстановления паспортов получено точное совпадение с [`parse_stage_tokens()`](../../src/simulator/parts.py):
     **`TWR = 2.812`**, **`dV = 3357.32 m/s`**, **`G_max = 10.486`**.
2. **Обнаруженный баг `AdamW` (`weight_decay` на паспортах `752..767`):**
   * Хотя backward-hook занулял градиенты по `embed_tokens.weight[:, 752:768]`, decoupled `weight_decay = 0.1` в `AdamW` сжимал эти значения на каждом шаге оптимизатора (за 623 шага — примерно на `1.0%`, что снижало `dV` до `3323.90 m/s`).
   * В сохранённых артефактах `stage1_model.pt` и `latest.pt` точные заводские паспорта восстановлены вызовом `inject_part_passports()`.
   * ~~**TODO перед Этапом 2:** в [`src/train/pretrain.py`](../../src/train/pretrain.py) (`build_optimizer`) исключить `embed_tokens.weight` из группы с `weight_decay`.~~ **Сделано в `0fc3a37`:** `build_optimizer` выносит `embed_tokens.weight` в группу без `weight_decay`, а тест в `tests/test_stage1_model_and_train.py` проверяет, что срез `752..767` не меняется после шагов оптимизатора.
3. **Качество свободной генерации (из `generation_samples.txt`):**
   * Модель уверенно подхватывает терминологию космонавтики, уравнений движения, `TWR` и `Isp`, однако свободная речь остаётся сырой и склонной к повторам (`equation of the equation`) и остаточной Markdown-разметке из веб-блогов `open_web_math` (`####`, `##### Share on other sites`).
   * Причина: `20.4M` уникальных токенов — это ~10× меньше классической нормы претрейна для 77M-модели.
   * **Варианты дальнейшего хода:** либо доучить `stage1_model.pt` на более крупном/чистом корпусе (`full`), либо сразу переходить к сборке 3D-симулятора `kerbin_sim.py` и **Этапу 2 (Midtrain)** ([02_STAGE_2_MIDTRAIN.md](../02_STAGE_2_MIDTRAIN.md)) со 100k–200k синтетических расчётов `[CALC]` и 30% реплеем физики.
