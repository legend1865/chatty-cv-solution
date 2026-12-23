# Chatty CV

Офлайн-решение для Raspberry Pi 5. Поддерживает определение говорящего по видео со звуком и без звука, оценку возрастной группы, классификацию мимики и жестов, а также узнавание предметов по пяти примерам.

Метрики и ограничения приведены в [отчёте](results_template.md). В [TRAINING.md](TRAINING.md) перечислены данные и веса.

## Повторить расчёт

Распакуйте исходный архив задания. Для подготовки клипов ASD установите FFmpeg и FFprobe и выполните из каталога архива:

```sh
python tools/prepare_asd.py data/asd/dev
python tools/prepare_asd.py data/asd/test
```

В каталоге решения установите зависимости в отдельном окружении Python 3.11. Здесь `/path/to/chatty-cv-test` — путь к распакованному заданию.

```sh
python -m pip install -r requirements-train.txt
python train.py /path/to/chatty-cv-test/data
python evaluate.py /path/to/chatty-cv-test
```

Команда `train.py` обучает классификатор возраста поверх готовой сети FairFace INT8. Шаг обучения можно пропустить при использовании готовых весов из `models/`. Скрипт оценки записывает ответы, JSON штатного счётчика и время запуска в `artifacts/`.

При оценке мимики передавайте весь каталог снимков за один запуск. Для каждой фотографии программа учитывает средние признаки по 50 визуально похожим изображениям в текущей партии. Разметка и идентификаторы актёров для этого не используются. При 50 снимках или меньше поправка отключается. Результат для отдельного снимка может измениться при смене состава партии.

## Образ

```sh
docker buildx build --platform linux/arm64 --load -t chatty-cv-solution:latest .
docker save chatty-cv-solution:latest | gzip > solution.tar.gz
python /path/to/chatty-cv-test/tools/check_submission.py solution.tar.gz
```

Образ также собирается заданием GitHub Actions **Build ARM64 submission**. Для запуска одной задачи используйте интерфейс `/solution/run <задача> /in /out/<ответ> [--variant av|v]`. Папку входа следует подключить только для чтения, вывод — отдельным томом. Для `pose`, `notebook` и `lips` команда возвращает код 3.
