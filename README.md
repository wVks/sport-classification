# Sport Video Classifier

Классификатор спортивных видео, определяющий вид спорта, пол и возрастную группу игроков на основе ансамбля готовых CV-моделей (CLIP, YOLOv8, FairFace, MediaPipe).

## 📋 Оглавление

- [Возможности](#-возможности)
- [Требования](#-требования)
- [Установка](#-установка)
- [Быстрый запуск](#-быстрый-запуск)
- [Конфигурация](#-конфигурация)
- [Структура проекта](#-структура-проекта)
- [Ограничения](#-ограничения)
- [Лицензия](#-лицензия)

---

## 🎯 Возможности

| Функция | Описание |
|---------|----------|
| **Определение спорта** | 10 классов: football, basketball, volleyball, tennis, swimming, boxing, gymnastics, athletics, hockey, wrestling |
| **Определение пола** | male / female / uncertain (требуется видимое лицо) |
| **Определение возраста** | youth (до 18) / adult / uncertain (требуется видимое лицо) |
| **Zero-shot классификация** | Не требует обучающей выборки — новый спорт можно добавить через конфиг |
| **Визуализация** | Опциональное размеченное видео с рамками, ключевыми точками и таблицей предсказаний |
| **Пакетная обработка** | Обработка папки с видео с сохранением структуры подпапок |

---

## 💻 Требования

| Компонент | Минимальная версия |
|-----------|-------------------|
| **OS** | Windows 10/11, Linux (Ubuntu 20.04+), macOS 12+ |
| **Python** | 3.10, 3.11, 3.12 |
| **RAM** | 8 GB (рекомендуется 16 GB) |
| **CPU** | Intel i5 / AMD Ryzen 5 или лучше |
| **Storage** | 3 GB свободного места (модели кэшируются) |
| **Internet** | Только при первом запуске (скачивание весов моделей) |

> 💡 Поддержка GPU (CUDA) опциональна — при наличии драйверов модели автоматически используют GPU.

---

## 📦 Установка

### 1. Клонирование репозитория

```bash
git clone https://github.com/wVks/sport-classification.git
cd sport-classifier
2. Создание виртуального окружения

bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
3. Установка зависимостей

bash
pip install -r sport_classifier/requirements.txt
4. Первый запуск (скачивание моделей)

При первом запуске автоматически скачиваются:

YOLOv8n weights (~6 MB)
CLIP ViT-B/32 (LAION weights, ~600 MB)
FairFace ViT (~300 MB)
YuNet ONNX (~3 MB)
⚠️ Модели кэшируются локально, повторная загрузка не требуется.
🚀 Быстрый запуск

Обработка одного видео




bash
# Базовый запуск (вывод JSON в консоль)
python -m sport_classifier.main --video "path/to/video.mp4" --config sport_classifier\configs\tier3_cpu.yaml --pretty

# Сохранение результата в файл
python -m sport_classifier.main --video "video.mp4" --config sport_classifier\configs\tier3_cpu.yaml --output result.json --pretty

# Создание размеченного видео
python -m sport_classifier.main --video "video.mp4" --config sport_classifier\configs\tier3_cpu_viz.yaml --viz-out marked.mp4 --output result.json --pretty
Пакетная обработка папки

bash
# Способ 1: запуск через PowerShell (Windows)
.\run_batch.ps1

# Способ 2: ручной запуск
python -m sport_classifier.batch --videos-dir batch_input --out-dir batch_output --config sport_classifier\configs\tier3_cpu.yaml --manifest batch_output\summary.csv --workers 1
Параметры batch-обработки:




Параметр	Описание
--videos-dir	Папка с исходными видео (поддерживает вложенные папки)
--out-dir	Папка для сохранения JSON-результатов
--viz-dir	(опционально) Папка для размеченных видео
--manifest	(опционально) CSV-файл со сводной таблицей
--workers	Количество параллельных процессов (каждый потребляет ~2-4 GB RAM)
Поддерживаемые форматы видео

mp4, mov, avi, mkv, webm



⚙️ Конфигурация

Все конфиги находятся в sport_classifier/configs/.

Доступные конфиги

Файл	Описание	Use case
tier3_cpu.yaml	Боевой конфиг: точность 75%, скорость 0.65 FPS	Офлайн-анализ, максимальное качество
tier3_cpu_viz.yaml	То же, но с увеличенным сэмплингом кадров	Отладка, создание размеченных видео
Пример настройки (отрывок из config)

yaml
sampling:
  base_fps: 1.0           # базовый FPS для сэмплинга
  boost_fps: 2.0          # ускоренный FPS при низкой уверенности
  max_frames: 60          # максимум кадров на видео
  early_stop_confidence: 0.92  # досрочная остановка

quality_gate:
  min_frames: 8           # минимальное число годных кадров
  min_brightness: 30      # минимальная яркость
  max_blur: 500           # максимальный blur (Лапласиан)

separator:
  player_threshold: 0.45  # порог "игрок vs зритель"
  field_detection: true   # детекция поля (зелёное/коричневое/льдистое)
  motion_flow: true       # оптический поток для движения

fusion:
  zero_shot_weight: 0.7   # вес CLIP для спорта
  face_weight: 1.2        # вес FairFace для пола/возраста
  pose_weight: 0.6        # вес MediaPipe позы
  confidence_threshold: 0.5  # порог uncertain
Смена устройства на GPU

В конфиге замените:

yaml
device: cpu   # device: cuda
⚠️ Требуется CUDA-совместимый GPU и установленный PyTorch с поддержкой CUDA.



📁 Структура проекта

text
sport-classifier/
├── README.md                           # этот файл
├── run_batch.ps1                       # PowerShell скрипт для пакетной обработки
│
├── sport_classifier/
│   ├── __init__.py
│   ├── main.py                         # запуск одного видео
│   ├── batch.py                        # пакетная обработка папки
│   │
│   ├── configs/                        # YAML конфигурации
│   │   ├── tier3_cpu.yaml              # боевой конфиг (CPU)
│   │   └── tier3_cpu_viz.yaml          # конфиг с визуализацией
│   │
│   ├── pipeline/                       # модули пайплайна
│   │   ├── cascade.py                  # оркестратор (главный класс)
│   │   ├── sampler.py                  # адаптивный сэмплинг кадров
│   │   ├── quality_gate.py             # фильтр тёмных/размытых кадров
│   │   ├── detector.py                 # YOLOv8 + ByteTrack
│   │   ├── separator.py                # игрок vs зритель
│   │   ├── tracks.py                   # управление треками
│   │   ├── zero_shot.py                # CLIP для определения спорта
│   │   ├── pose_extractor.py           # MediaPipe поза
│   │   ├── face_extractor.py           # YuNet + FairFace
│   │   ├── audio_extractor.py          # звуковой канал (опционально)
│   │   ├── fusion.py                   # агрегация предсказаний
│   │   └── visualizer.py               # отрисовка размеченного видео
│   │
│   ├── training/                       # опциональная донастройка (отключена)
│   ├── evaluation/                     # скрипты для расчёта метрик
│   │
│   └── models_cache/                   # кэш весов моделей
│       ├── yolov8n.pt                  # YOLOv8 weights
│       └── yunet_2023mar.onnx          # YuNet ONNX
│
└── requirements.txt                    # зависимости с фиксированными версиями



## 🔄 Воспроизводимость

- **Версии пакетов:** зафиксированы в `requirements.txt`
- **Кэширование моделей:** веса сохраняются в `models_cache/`



📄 Лицензия

MIT License. Проект использует следующие открытые модели и библиотеки:

YOLOv8 (GPL-3.0) — Ultralytics
CLIP (MIT) — OpenAI / LAION
FairFace (MIT) — HuggingFace
MediaPipe (Apache 2.0) — Google