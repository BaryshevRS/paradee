# Локальная интеграция улучшенного синтеза Paradee

Одобренный [вариант A](training/out/pause-fall/phrase-block.wav) включён по умолчанию в Python и CLI этого чекаута. Используй `Paradee()` со штатными весами Paradee 1.3 INT8, голосом `af_heart` и скоростью 1,0. Для обновления уже запущенного приложения перезапусти процесс с обновлённым пакетом. Передавай полный связный текст и оставляй разбиение на части движку.

С другими голосами, скоростями и FP32 сохраняется штатный синтез. При переключении голоса или скорости на одном экземпляре Python движок загружает исходный граф при первом таком запросе и использует его повторно. Граф автоматически меняется только для исходного файла с SHA-256 ниже. Для контрольного прогона отключи фильтр через `Paradee(smooth_releases=False)` или `--no-smooth-releases`. Явный `smooth_releases=True` или `--smooth-releases` требует совместимых настроек.

Движок собирает граф A в памяти при загрузке. По прогнозу громкости модель выделяет участки речи между паузами. В первом блоке предсказания высоты тона оба слоя нормализации вычисляют статистику отдельно для каждого участка. На длинной реплике может измениться интонация.

Вариант A расширяет D+ на внутренние паузы. В графе работают фильтр пульсации 40 Гц, сглаживание гармонического отклика и усиления шума на 80 Гц и ограничитель мощности гармонического источника. Локальная фазовая поправка сбрасывается в неозвученном промежутке. На каждую часть текста приходится один вызов ONNX. Сохраняются длительности фонем и полное затухание. [Контрольная запись и параметры](PROBLEM.md#вариант-a-по-умолчанию).

## Подготовка

Выполняй команды из корня чекаута. Пакет `onnx` входит в основные зависимости. Чтобы обновить существующее окружение, выполни `uv pip install --python .venv/bin/python -e .`.

Если рабочая `.venv` уже есть, используй её. Для нового окружения на Python 3.12:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e . \
  'onnx==1.23.2' 'onnxruntime==1.32.0' 'soundfile==0.14.0' 'misaki==0.9.4' \
  'en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
```

В каталоге модели нужны `config.json` и `paradee_int8.onnx`. Если их нет, скачай оба файла из релиза `v1.3`:

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
from shutil import copyfile
from huggingface_hub import hf_hub_download

directory = Path("training/hf/paradee-1.3")
directory.mkdir(parents=True, exist_ok=True)
for filename in ("config.json", "onnx/paradee_int8.onnx"):
    target = directory / Path(filename).name
    if not target.exists():
        source = hf_hub_download(
            "sahilmahendrakar/Paradee-8M-v1.3", filename, revision="v1.3"
        )
        copyfile(source, target)
PY
shasum -a 256 training/hf/paradee-1.3/{config.json,paradee_int8.onnx}
```

Ожидаемые SHA-256:

```text
021428dbdf35d2cc1d25f66e012ca2fef0439326eb3d60bea79955e223fdd713  config.json
f68ed87562d040693dd0dd34e99c11b35ca24294e2149b840503bd1f25a2199f  paradee_int8.onnx
```

После подготовки синтез выполняется локально.

## Обычная генерация

```sh
.venv/bin/python -m paradee --model-dir training/hf/paradee-1.3 \
  "I looked at your boot, then at the muddy print, then back at you." -o /tmp/paradee-patched.wav
```

Для повторных запросов создай движок один раз. В Python он возвращает моно `float32` с частотой 24 кГц. Длительности фонем и временные метки остаются исходными.

```python
from paradee import Paradee, SAMPLE_RATE
import soundfile as sf

tts = Paradee(model_path="training/hf/paradee-1.3/paradee_int8.onnx",
              config_path="training/hf/paradee-1.3/config.json")
audio, words = tts.with_timestamps("And where do you live now?")
sf.write("/tmp/now.wav", audio, SAMPLE_RATE, subtype="PCM_16")
```

Для вызова из отдельного процесса можно опустить текст в аргументах, передать его в stdin в UTF-8 и прочитать WAV после завершения команды с кодом 0.

Для повторения одобренной записи в Python с ONNX Runtime 1.32.0 импортируй `A_SEED` из `paradee._phrase` и вызови `onnxruntime.set_seed(A_SEED)` до создания движка. Первым запросом передай текст из [инструкции воспроизведения](PROBLEM.md#вариант-a-по-умолчанию). CLI устанавливает это значение автоматически.

### Готовый ONNX для приложения

Если приложение загружает модель напрямую, передай ему [готовый граф A](training/out/pause-fall/paradee_int8_a.onnx) и исходный `config.json`. Входы и выход совпадают со штатными. Укажи `voice=0`, `speed=1.0`. Фильтр уже встроен. Передавай этот файл без дополнительных флагов. Чтобы получить исходный звук, загрузи исходную модель с отключённым фильтром. Для сборки графа A из исходных весов выполни

```sh
.venv/bin/python - <<'PY'
from pathlib import Path
from paradee._phrase import build_a

source = Path("training/hf/paradee-1.3/paradee_int8.onnx")
target = Path("training/out/pause-fall/paradee_int8_a.onnx")
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(build_a(source.read_bytes()))
PY
shasum -a 256 training/out/pause-fall/paradee_int8_a.onnx
```

SHA-256 графа A равен `cc4ffd11cc12e8d2f043a515fbcc797ecc15ec14a4f45019cb3e32b607441fb5`. Если приложение напрямую загружало прежний граф, замени путь на `paradee_int8_a.onnx` и пересоздай сессию.

## Прежний режим с повторным синтезом

Для воспроизведения прежнего варианта выбери `Paradee(repair_pauses=True)` или `--repair-pauses`. Два режима взаимоисключающие. Этот вариант находит паузы по готовому сигналу и пересинтезирует участки перед ними. CLI и [скрипт A/B](training/experiments/af_heart_paragraph/all_pause_endings.py) устанавливают `onnxruntime.set_seed(42)`. Примеры с журналом ниже относятся только к этому режиму.

### Сравнение A/B и журнал пауз

Передавай текст через stdin в UTF-8. Это также работает с апострофами, кавычками и переносами строк.

```sh
PYTHONPATH=. .venv/bin/python training/experiments/af_heart_paragraph/all_pause_endings.py \
  -o /tmp/paradee-patched.wav --ab /tmp/paradee-stock-vs-patched.wav <<'TEXT'
I looked at your boot, then at the muddy print, then back at you.
TEXT
```

В приложении запусти процесс с рабочим каталогом чекаута, `PYTHONPATH`, указывающим на его корень, и аргументами `-o /абсолютный/путь.wav`. Передай текст в stdin, дождись кода выхода 0 и прочитай WAV. Для параллельных вызовов выдавай каждому запросу отдельный путь. В stdout выводятся отметки обнаруженных пауз. `patched` означает, что участок перед паузой обработан, `skipped` — что алгоритм его пропустил. Для обычной генерации достаточно `-o`. С флагом `--ab` второй файл содержит штатный вариант, 0,6 с тишины и обработанный вариант из того же дубля.

### Повторные сравнения из Python

Запускай интеграцию в том же окружении. Добавь корень чекаута и каталог эксперимента в `PYTHONPATH`. Подними один экземпляр `PauseSpeech` на рабочий процесс и передавай ему запросы последовательно. Так модель загрузится один раз, а декодер сможет обрабатывать до трёх пауз одновременно внутри одной части текста.

```sh
PYTHONPATH=.:training/experiments/af_heart_paragraph .venv/bin/python - <<'PY'
import numpy as np
import soundfile as sf

from all_pause_endings import PauseSpeech, SAMPLE_RATE

engine = PauseSpeech()

def synthesize(text, output_path):
    parts = [patched for _, patched, _ in engine.generate(text)]
    if not parts:
        raise ValueError("Provide text containing speech")
    sf.write(output_path, np.concatenate(parts), SAMPLE_RATE, subtype="PCM_16")

synthesize("I looked at your boot, then at the muddy print, then back at you.",
           "/tmp/paradee-from-python.wav")
PY
```

Каждая часть, которую отдаёт `generate()`, содержит исходный и обработанный массивы `int16` и журнал пауз. Для обычного WAV пиши обработанные массивы в порядке выдачи. Для сравнения бери оба массива из того же вызова, поскольку отдельные запуски могут получить разное шумовое возбуждение.

### Проверка повторного синтеза

Проверь, что WAV моно, 24 кГц, PCM16, а в журнале контрольной фразы стоят три отметки `patched` для `boot`, `print` и `you`. Для слуховой проверки возьми длинную реплику из [input.json](training/experiments/af_heart_paragraph/input.json) и сравни обе половины A/B, включая `Say it back to me` и финальное `goodbye`. Для известных ограничений и результатов прослушивания см. [PROBLEM.md](PROBLEM.md).
