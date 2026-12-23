# Отчёт Chatty CV

Решение legend1865. Тестовый набор из архива Chatty CV v1.

## Результаты

| Задача | Ответы | Баллы задачи | Время полного запуска, с |
|---|---|---:|---:|
| asd_av | `asd_av.csv` | 0.00 | 154.31 |
| asd_v | `asd_v.csv` | 0.00 | 92.70 |
| age | `age.csv` | 4.14 | 233.31 |
| mood | `mood.csv` | 4.25 | 44.40 |
| gestures | `gestures.csv` | 7.83 | 82.49 |
| teach | `teach.csv` | 0.00 | 55.71 |

Время измерено на Windows, Intel Core i5-9400F, одним запуском на задачу, с учётом старта Python, чтения данных и записи CSV. Вычисления OpenCV, ONNX Runtime и BLAS настроены на один поток, декодер OpenCV использует настройки по умолчанию. Замеры на Raspberry Pi 5 и итоговая оценка на скрытых данных отсутствуют.

Модули `pose`, `notebook` и `lips` пропущены.

В v1.5.0 макро-F1 мимики выросла с 0,6214 до 0,6732 при пороге 0,65. Сбалансированная точность определения говорящего со звуком изменилась с 70,08% до 77,75%, без звука с 65,81% до 66,44%. Для возраста, жестов и предметов сохранены результаты v1.4.0. Время зависит от загрузки компьютера, часть задач запускалась параллельно.

Проверка причинности на восьми клипах дала 82 из 82 совпавших ответов в каждом режиме ASD.

## Подход и ограничения

- **Кто говорит.** Ансамбли деревьев анализируют движение и контраст в нескольких полосах области рта, скользящее окно до 1,6 с, средние по последним 25 наблюдениям и движение других лиц на текущем кадре. Оцениваются изменения признаков за 3 и 7 наблюдений и разброс за последние 5 относительно истории. В режиме AV Silero VAD оценивает вероятность речи блоками по 32 мс. Берутся только полностью прозвучавшие блоки и средние за последние 1, 4, 10, 20 и 40 блоков. Режим AV также использует энергию четырёх частотных полос в последних трёх окнах по 100 мс. Сопоставление участков лица между кадрами учитывает небольшие смещения головы. Границы решения подобраны на `dev` с разбиением по фильмам. Движение головы может имитировать речь, а общий звук может относиться к другому человеку.
- **Возраст.** Используется FairFace INT8 с входом 128×128 после обрезки 7% с каждого края. Девять центрированных оценок возраста преобразуются в три класса логистической регрессией, обученной на dev. В первом прогоне выбор максимальной оценки без регрессии дал 67,33% на открытом тесте. Модель сравнивалась с вариантом 160×160, который на синтетических кадрах ARM64 занимал 23,60 мс на лицо. Состав предобучения документирован неполно, пересечение с открытым тестом не исключено.
- **Мимика.** Из трёх слоёв MobileFaceNet извлекаются 1408 признаков. В партии из более чем 50 изображений из признаков вычитается 75% разницы между локальным и общим средним. Для локального среднего используются 50 ближайших изображений по сходству выровненных по яркости миниатюр 20×20. Разметка и актёр при распознавании неизвестны. Предсказания зависят от состава партии. В попарных решениях SVC оценка спокойного выражения повышена на 0,45. Без этой поправки первый прогон дал макро-F1 0,6800 и 25,48% ложных тревог на спокойных лицах. После поправки таких ошибок 16,41% против 31,08% в v1.4.0. Разрыв сбалансированной точности по полю race увеличился с 0,54 до 18,23 п. п. при лимите 8. Самая низкая точность у группы Asian (49,86%). Это ограничивает переносимость результата.
- **Жесты.** Логистическая регрессия классифицирует максимальные оценки YOLOX Tiny на входе 256×192. Второй классификатор учитывает весь кадр через MobileNetV2 и отклоняет сомнительные ответы. Ложных срабатываний стало 2 из 150 вместо 56. Макро-F1 снизилась с 0,942 до 0,907. Модель распознала только 55 из 150 указательных жестов. Пороги для двух классов уточнялись после просмотра ошибок на открытом тесте. Возможное пересечение выборок HaGRID описано в [TRAINING.md](TRAINING.md).
- **Узнавание.** MobileNetV2 извлекает признаки из полного кадра и области рядом с рукой. Признаки центрируются по галерее текущего эпизода. Для каждого класса усредняются сходства с двумя ближайшими примерами. Итоговая оценка на 25% зависит от лучшего сходства и на 75% от отрыва от второго класса. Порог выбран по 90-му процентилю оценок незнакомых предметов dev. На test доля ошибочно принятых незнакомых предметов снизилась с 30,67% до 20%, а точность знакомых с 12,78% до 10,28%. Дополнительный порог не даёт баллов до прохождения главного.

Чаще всего модели путали следующие пары на `test`.

- **age** — `adult → teen` (1479), `adult → child` (362), `teen → adult` (331).
- **mood** — `angry → calm` (169), `angry → sad` (66), `happy → angry` (61).
- **gestures** — `point → no_gesture` (89), `like → no_gesture` (24), `call → no_gesture` (15).
- **teach** — `item03 → unknown` (29), `item05 → unknown` (28), `item04 → unknown` (27).

## Полный вывод штатного счётчика

### asd_av

```text
metric                                           value    threshold   target  verdict  points
ASD mAP                                         0.6825  >= 0.85         0.93  FAIL      0.00
ASD AUC                                         0.8547  >= 0.9          0.95  FAIL      0.00
ASD balanced accuracy                           0.7775  >= 0.82          0.9  FAIL      0.00
ASD balanced accuracy small faces               0.6395  >= 0.7          0.82  FAIL      0.00
ASD start delay p90 s                           0.2000  <= 0.4           0.2  PASS*     0.00
ASD stop delay p90 s                            1.4000  <= 0.4           0.2  FAIL*     0.00
ASD missed speech segments                      0.0564  <= 0.1          0.03  PASS*     0.00
* главная метрика «ASD balanced accuracy» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "rows": 12940,
 "rows without answer (counted as score 0, not speaking)": 0,
 "speaking rows": 3498,
 "small face rows (<60 px)": 2070,
 "speech segments >= 0.6 s": 195,
 "variant": "audio+video"
}
```

### asd_v

```text
metric                                           value    threshold   target  verdict  points
ASD mAP                                         0.4690  >= 0.5          0.75  FAIL      0.00
ASD AUC                                         0.7191  >= 0.8           0.9  FAIL      0.00
ASD balanced accuracy                           0.6644  >= 0.72         0.82  FAIL      0.00
ASD balanced accuracy small faces               0.4998  >= 0.62         0.75  FAIL      0.00
ASD start delay p90 s                           0.4000  <= 0.6           0.3  PASS*     0.00
ASD stop delay p90 s                            2.8000  <= 0.6           0.3  FAIL*     0.00
ASD missed speech segments                      0.1795  <= 0.25          0.1  PASS*     0.00
* главная метрика «ASD balanced accuracy» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "rows": 12940,
 "rows without answer (counted as score 0, not speaking)": 0,
 "speaking rows": 3498,
 "small face rows (<60 px)": 2070,
 "speech segments >= 0.6 s": 195,
 "variant": "video only"
}
```

### age

```text
metric                                           value    threshold   target  verdict  points
age recall child                                0.7389  >= 0.85         0.95  FAIL      0.00
age recall teen                                 0.5318  >= 0.4           0.7  PASS      7.76
age recall adult                                0.7760  >= 0.9          0.97  FAIL      0.00
age balanced accuracy                           0.6822  >= 0.68         0.85  PASS      6.05
age worst race gap                              0.0433  <= 0.05         0.02  PASS      6.90
task points (mean of the metrics above)           4.14

Details:
{
 "items": 10954,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "adult -> adult": 6377,
  "adult -> child": 362,
  "adult -> teen": 1479,
  "child -> adult": 100,
  "child -> child": 1149,
  "child -> teen": 306,
  "teen -> adult": 331,
  "teen -> child": 222,
  "teen -> teen": 628
 },
 "balanced accuracy by race": {
  "Black": 0.6713030180688514,
  "East Asian": 0.6389481861901659,
  "Indian": 0.6865371467377154,
  "Latino_Hispanic": 0.6973058549232412,
  "Middle Eastern": 0.6998972111668093,
  "Southeast Asian": 0.6701648186336397,
  "White": 0.6717539890421779
 }
}
```

### mood

```text
metric                                           value    threshold   target  verdict  points
mood macro F1                                   0.6732  >= 0.65          0.8  PASS      6.62
mood calm called sad or angry                   0.1641  <= 0.1          0.03  FAIL      0.00
mood worst race gap                             0.1823  <= 0.08         0.03  FAIL      0.00
mood worst age group gap                        0.0254  <= 0.08         0.03  PASS     10.37
task points (mean of the metrics above)           4.25

Details:
{
 "items": 2210,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "angry -> angry": 549,
  "angry -> calm": 169,
  "angry -> happy": 51,
  "angry -> sad": 66,
  "calm -> angry": 40,
  "calm -> calm": 414,
  "calm -> happy": 19,
  "calm -> sad": 45,
  "happy -> angry": 61,
  "happy -> calm": 45,
  "happy -> happy": 517,
  "happy -> sad": 9,
  "sad -> angry": 47,
  "sad -> calm": 59,
  "sad -> happy": 18,
  "sad -> sad": 101
 },
 "F1 by mood": {
  "calm": 0.6871369294605809,
  "happy": 0.83589329021827,
  "sad": 0.452914798206278,
  "angry": 0.716710182767624
 },
 "balanced accuracy by race": {
  "African American": 0.6743455192831664,
  "Asian": 0.4986030454679262,
  "Caucasian": 0.6989624415053596
 },
 "balanced accuracy by age group": {
  "20-29": 0.6879764571236202,
  "30-44": 0.690866210679355,
  "45+": 0.6555157838916963
 }
}
```

### gestures

```text
metric                                           value    threshold   target  verdict  points
gestures macro F1                               0.9072  >= 0.9          0.97  PASS      6.41
gesture palm stop F1                            0.9831  >= 0.95         0.99  PASS      9.31
gestures false on no_gesture                    0.0133  <= 0.02        0.005  PASS      7.78
task points (mean of the metrics above)           7.83

Details:
{
 "items": 1500,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "call -> call": 135,
  "call -> no_gesture": 15,
  "dislike -> dislike": 133,
  "dislike -> no_gesture": 14,
  "dislike -> point": 3,
  "fist -> fist": 148,
  "fist -> one": 1,
  "fist -> point": 1,
  "like -> call": 1,
  "like -> like": 123,
  "like -> no_gesture": 24,
  "like -> point": 2,
  "no_gesture -> call": 1,
  "no_gesture -> no_gesture": 148,
  "no_gesture -> point": 1,
  "ok -> fist": 1,
  "ok -> no_gesture": 4,
  "ok -> ok": 143,
  "ok -> point": 2,
  "one -> fist": 3,
  "one -> no_gesture": 2,
  "one -> one": 142,
  "one -> point": 3,
  "palm -> no_gesture": 5,
  "palm -> palm": 145,
  "peace -> no_gesture": 2,
  "peace -> one": 1,
  "peace -> peace": 147,
  "point -> call": 1,
  "point -> fist": 1,
  "point -> like": 4,
  "point -> no_gesture": 89,
  "point -> point": 55
 },
 "F1 by gesture": {
  "call": 0.9375,
  "dislike": 0.9399293286219081,
  "fist": 0.976897689768977,
  "like": 0.8880866425992779,
  "no_gesture": 0.6534216335540839,
  "ok": 0.9761092150170648,
  "one": 0.9659863945578231,
  "palm": 0.9830508474576272,
  "peace": 0.98989898989899,
  "point": 0.5069124423963134
 }
}
```

### teach

```text
metric                                           value    threshold   target  verdict  points
teach known accuracy                            0.1028  >= 0.45          0.8  FAIL      0.00
teach unknown accepted                          0.2000  <= 0.2          0.05  PASS*     0.00
* главная метрика «teach known accuracy» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "known items": 360,
 "unknown items": 150,
 "answers with a label that is not item01..item12 or unknown (counted wrong)": {}
}
```

## Веса и лицензии

Размеры файлов весов и порогов — `age.npz` 0.7 КиБ, `asd_av.npz` 21.0 КиБ, `asd_v.npz` 21.0 КиБ, `fairface-int8.onnx` 21010.2 КиБ, `fer.onnx` 4679.6 КиБ, `gestures.npz` 11.7 КиБ, `hagrid-yolox.onnx` 19749.0 КиБ, `mobilenetv2-12.onnx` 13637.3 КиБ, `mood.npz` 18098.6 КиБ, `silero-vad.onnx` 2273.0 КиБ, `teach.npz` 0.2 КиБ.

Источники, условия использования и состав обучения перечислены в [TRAINING.md](TRAINING.md).
