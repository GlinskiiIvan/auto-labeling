# Авторазметка текстовым промптом на SAM 3 (демо)

Учебный CLI-проект: берёт изображения из входной папки, промпты из
`config.yaml`, находит **все экземпляры** описанного концепта моделью
[SAM 3](https://github.com/facebookresearch/sam3) и сохраняет результаты.
Сервера и фронтенда нет.

Для каждого изображения и каждого промпта создаются:

| Файл | Что это |
|---|---|
| `masks/<image>__<label>.png` | Объединённая бинарная маска всех найденных экземпляров (белое — объект) |
| `masks_instances/<image>__<label>__000.png` | Бинарная маска каждого экземпляра отдельно |
| `overlays/<image>__<label>.png` | Маска полупрозрачно наложена на оригинал, плюс рамки, подписи и confidence |
| `transparent/<image>__<label>.png` | RGBA-вырезка: оригинал внутри маски, прозрачный фон снаружи |
| `metadata/<image>.json` | Промпты, количество экземпляров, score, bbox, площади, пути к файлам |

## Требования

- Linux x86_64, Python 3.12+ (проект проверен на Python 3.14).
- GPU с CUDA 12.8 — рекомендуется. CPU тоже работает, но медленно:
  на 16-ядерном CPU одно изображение занимает примерно 2–3 минуты.
- Доступ к весам `facebook/sam3` на Hugging Face: нужно принять лицензию и
  авторизоваться токеном. Репозиторий модели **gated**.

## Установка

1. Примите лицензию модели:
   <https://huggingface.co/facebook/sam3>.

2. Создайте `venv` и установите зависимости:

   ```bash
   # CPU-сборка PyTorch (по умолчанию)
   ./scripts/setup_env.sh

   # или GPU-сборка для CUDA 12.8
   TORCH_FLAVOR=cu128 ./scripts/setup_env.sh
   ```

   Окружение создаётся в `.venv`; скрипт можно запускать повторно.
   SAM 3 ставится в editable-режиме из `third_party/sam3`
   (зафиксированный commit, см. `scripts/setup_env.sh`).

3. Авторизуйтесь в Hugging Face (один раз):

   ```bash
   .venv/bin/hf auth login
   # либо: export HF_TOKEN=hf_...
   ```

## Запуск

1. Отредактируйте промпты и параметры в `config.yaml`.
2. Запустите пакетную обработку:

   ```bash
   .venv/bin/python scripts/run_inference.py
   ```

   Результаты появятся в `outputs/`. Прогресс и время на каждый промпт
   пишутся в лог.

Полезные варианты:

```bash
# проверить конфиг и список изображений, не загружая модель
.venv/bin/python scripts/run_inference.py --dry-run

# разовые промпты вместо конфига, только первые 2 изображения
.venv/bin/python scripts/run_inference.py --prompt "person" --prompt "shoe" --limit 2

# свои папки и локальный чекпоинт
.venv/bin/python scripts/run_inference.py \
    --input-dir /data/images --output-dir /data/labels \
    --checkpoint /models/sam3.pt

# продолжить после прерывания: обработанные изображения пропускаются
.venv/bin/python scripts/run_inference.py --skip-existing
```

## Конфиг

Имя файла по умолчанию — `config.yaml`. Относительные пути считаются от
директории конфига.

| Поле | Смысл |
|---|---|
| `input_dir` | Папка с изображениями (`.jpg`, `.png`, `.webp`, `.tif` и т.п.) |
| `output_dir` | Папка для результатов |
| `prompts` | Список строк или объектов `{label, text}`; `label` идёт в имена файлов и JSON, `text` — в SAM 3 |
| `confidence_threshold` | Порог score, по умолчанию 0.5 |
| `device` | `auto` / `cpu` / `cuda` (также `cuda:0`) |
| `checkpoint_path` | Локальный `sam3.pt`; `null` — скачать `facebook/sam3` из HF |
| `save_instance_masks` | Сохранять ли маски отдельных экземпляров |
| `mask_alpha` | Непрозрачность цветной маски на overlay (0–1) |
| `draw_boxes` | Рисовать ли рамки и подписи на overlay |
| `recursive` | Обходить ли подпапки; тогда в имя файлов попадает путь |
| `skip_existing` | Пропускать изображения, для которых уже есть актуальный metadata |
| `cpu_threads` | Число потоков PyTorch на CPU; `null` — по умолчанию |

Пример промптов:

```yaml
prompts:
  - label: person
    text: person
  - label: red_jacket
    text: "person in red"
  - car
```

Короткие английские существительные/фразы работают лучше всего: SAM 3
обучен на открытой лексике, но промпт — это именно понятие, а не
инструкция вроде «найди все машины на картинке».

## Структура результата

Для `inputs/test_image.jpg` и промпта `person`:

```text
outputs/
├── masks/
│   └── test_image__person.png
├── masks_instances/
│   ├── test_image__person__000.png
│   └── test_image__person__001.png
├── overlays/
│   └── test_image__person.png
├── transparent/
│   └── test_image__person.png
└── metadata/
    └── test_image.json
```

Фрагмент `metadata/test_image.json`:

```json
{
  "image": "test_image.jpg",
  "width": 1280,
  "height": 720,
  "threshold": 0.5,
  "prompts": {
    "person": {
      "text": "person",
      "num_instances": 7,
      "union_area_px": 123456,
      "instances": [
        {
          "index": 0,
          "score": 0.97,
          "box_xyxy": [100.0, 200.0, 300.0, 500.0],
          "area_px": 12345
        }
      ],
      "outputs": {
        "mask": "masks/test_image__person.png",
        "overlay": "overlays/test_image__person.png",
        "transparent": "transparent/test_image__person.png",
        "instance_masks": ["masks_instances/test_image__person__000.png"]
      }
    }
  }
}
```

Если по промпту ничего не найдено, файлы всё равно создаются: маска чёрная,
overlay совпадает с оригиналом, вырезка полностью прозрачная. Это удобно для
дальнейшей разметки и поиска «пустых» кадров.

## Как устроено

- `scripts/run_inference.py` → `autolabel/cli.py` → `autolabel/pipeline.py`.
- `autolabel/model.py` — обёртка над `Sam3Processor`: кодирует изображение
  один раз, затем выполняет все промпты, переиспользуя признаки.
- `autolabel/render.py` — сохранение масок, overlay и RGBA-вырезок.
- `autolabel/sam3_compat.py` — CPU-совместимость (см. ниже).
- `third_party/sam3` — клон официального репозитория, ставится в `.venv`.

Изображения читаются с учётом EXIF-ориентации. Поддерживаемые расширения:
`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`.

## Особенности и ограничения

- **Веса gated.** Без принятой лицензии и токена HF скрипт завершится
  понятной ошибкой и подсказкой, что сделать.
- **CPU.** Официально SAM 3 рассчитан на CUDA; для работы на CPU добавлены
  in-memory шимы: отключены CUDA-кэши позиционных энкодингов, а
  `pin_memory()` становится no-op. Исходники SAM 3 не изменяются.
  Инференс идёт под `bfloat16` autocast — так же, как в официальных примерах.
- **Версия PyTorch зафиксирована (2.10.0).** Более новые версии (2.16)
  удалили `torch.jit.script`, а SAM 3 его использует при импорте.
- **NumPy 2 на Python 3.14.** SAM 3 в метаданных требует `numpy<2`, но для
  Python 3.14 таких колёс нет. Установка идёт с `--no-deps`, используется
  NumPy 2.x; путь инференса с ним работает.
- **Triton** импортируется SAM 3 безусловно, хотя на CPU его ядра не
  выполняются. Пакет ставится из PyPI.
- **Не является готовым датасетом.** Проект сохраняет маски и метаданные;
  экспорт в COCO/YOLO/другой формат пока не делается.

## Проверка без весов

Тесты не требуют SAM 3 и проверяют рендер и файловую структуру на
синтетическом бэкенде:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Пример формата overlay (синтетические маски, **не** результат SAM 3):

![Пример overlay](docs/example_overlay_synthetic.png)

## Диагностика

- `SAM 3 checkpoints are gated on Hugging Face...` — примите лицензию и
  выполните `.venv/bin/hf auth login` (или задайте `HF_TOKEN`).
- `CUDA was requested but is not available` — используйте `device: auto`
  или `device: cpu`, либо установите CUDA-сборку PyTorch.
- `Load model`/`No module named ...` — проверьте, что команда запускается
  через `.venv/bin/python`, а `./scripts/setup_env.sh` выполнен.
