# Отчёт Chatty CV

Решение legend1865. Тестовый набор из архива Chatty CV v1.
Промежуточный отчёт. Метрики ASD и образ ARM64 появятся после подготовки клипов.


## Результаты

| Задача | Ответы | Баллы задачи | Время полного запуска, с |
|---|---|---:|---:|
| age | `age.csv` | 0.00 | 227.36 |
| mood | `mood.csv` | 0.00 | 59.31 |
| gestures | `gestures.csv` | 0.00 | 48.82 |
| teach | `teach.csv` | 0.00 | 24.69 |

Время измерено на Windows, Intel Core i5-9400F, одним запуском на задачу, с учётом старта Python, чтения данных и записи CSV. OpenCV и BLAS настроены на один поток, декодер OpenCV использует настройки по умолчанию. Замеры на Raspberry Pi 5 и итоговая оценка на скрытых данных отсутствуют.

Модули `pose`, `notebook` и `lips` пропущены.

## Подход и ограничения

- **Кто говорит.** На текущем кадре вырезается рамка лица. Признаки описывают недавнее движение в области рта относительно верхней части лица, контраст и размер. Вариант AV дополняется энергией четырёх частотных полос в трёх последних окнах по 100 мс. Логистическая регрессия обучена отдельно для каждого варианта. Движение головы может имитировать речь, а общий звук может относиться к другому человеку.
- **Возраст и мимика.** Локальные градиенты HOG и уменьшенное изображение с выровненной яркостью подаются в сбалансированную логистическую регрессию. Модель мимики валидируется на актёрских выражениях из задания.
- **Жесты.** Та же схема на целом кадре. Мелкие руки и фон затрудняют классификацию. Выделение области руки могло бы снизить влияние фона.
- **Узнавание.** Для пяти примеров на каждый предмет строятся гистограммы цветов и HOG. Метка определяется по среднему сходству двух лучших примеров класса и отрыву от следующего класса. Пороги выбраны по `dev`. Сходные цвета у разных объектов могут приводить к ошибкам при слабом освещении или смене ракурса.

Чаще всего модели путали следующие пары на `test`.

- **age** — `adult → teen` (1653), `adult → child` (960), `teen → adult` (485).
- **mood** — `happy → angry` (142), `calm → angry` (116), `angry → sad` (97).
- **gestures** — `one → peace` (26), `call → like` (23), `one → palm` (23).
- **teach** — `item11 → unknown` (30), `item12 → unknown` (30), `item03 → unknown` (30).

## Полный вывод штатного счётчика

### age

```text
metric                                           value    threshold   target  verdict  points
age recall child                                0.5717  >= 0.85         0.95  FAIL*     0.00
age recall teen                                 0.3446  >= 0.4           0.7  FAIL*     0.00
age recall adult                                0.6820  >= 0.9          0.97  FAIL*     0.00
age balanced accuracy                           0.5328  >= 0.68         0.85  FAIL      0.00
age worst race gap                              0.0154  <= 0.05         0.02  PASS*     0.00
* главная метрика «age balanced accuracy» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "items": 10954,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "adult -> adult": 5605,
  "adult -> child": 960,
  "adult -> teen": 1653,
  "child -> adult": 276,
  "child -> child": 889,
  "child -> teen": 390,
  "teen -> adult": 485,
  "teen -> child": 289,
  "teen -> teen": 407
 },
 "balanced accuracy by race": {
  "Black": 0.5258461954554141,
  "East Asian": 0.5173549361373557,
  "Indian": 0.5282966388473455,
  "Latino_Hispanic": 0.5295700559376767,
  "Middle Eastern": 0.5446088566800579,
  "Southeast Asian": 0.5187177931582115,
  "White": 0.541545702793856
 }
}
```

### mood

```text
metric                                           value    threshold   target  verdict  points
mood macro F1                                   0.5375  >= 0.65          0.8  FAIL      0.00
mood calm called sad or angry                   0.3803  <= 0.1          0.03  FAIL*     0.00
mood worst race gap                             0.0557  <= 0.08         0.03  PASS*     0.00
mood worst age group gap                        0.0593  <= 0.08         0.03  PASS*     0.00
* главная метрика «mood macro F1» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "items": 2210,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "angry -> angry": 570,
  "angry -> calm": 83,
  "angry -> happy": 85,
  "angry -> sad": 97,
  "calm -> angry": 116,
  "calm -> calm": 283,
  "calm -> happy": 38,
  "calm -> sad": 81,
  "happy -> angry": 142,
  "happy -> calm": 51,
  "happy -> happy": 397,
  "happy -> sad": 42,
  "sad -> angry": 73,
  "sad -> calm": 48,
  "sad -> happy": 40,
  "sad -> sad": 64
 },
 "F1 by mood": {
  "calm": 0.5757884028484231,
  "happy": 0.6661073825503355,
  "sad": 0.25147347740667975,
  "angry": 0.6566820276497696
 },
 "balanced accuracy by race": {
  "African American": 0.5214993241492475,
  "Asian": 0.47965986030454677,
  "Caucasian": 0.5460016870733977
 },
 "balanced accuracy by age group": {
  "20-29": 0.5818987999799098,
  "30-44": 0.5426420121974246,
  "45+": 0.47605266793222994
 }
}
```

### gestures

```text
metric                                           value    threshold   target  verdict  points
gestures macro F1                               0.2194  >= 0.9          0.97  FAIL      0.00
gesture palm stop F1                            0.1582  >= 0.95         0.99  FAIL      0.00
gestures false on no_gesture                    0.6267  <= 0.02        0.005  FAIL*     0.00
* главная метрика «gestures macro F1» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "items": 1500,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "call -> call": 48,
  "call -> dislike": 10,
  "call -> fist": 5,
  "call -> like": 23,
  "call -> no_gesture": 10,
  "call -> ok": 13,
  "call -> one": 14,
  "call -> palm": 9,
  "call -> peace": 11,
  "call -> point": 7,
  "dislike -> call": 4,
  "dislike -> dislike": 69,
  "dislike -> fist": 12,
  "dislike -> like": 8,
  "dislike -> no_gesture": 10,
  "dislike -> ok": 6,
  "dislike -> one": 11,
  "dislike -> palm": 7,
  "dislike -> peace": 12,
  "dislike -> point": 11,
  "fist -> call": 15,
  "fist -> dislike": 16,
  "fist -> fist": 29,
  "fist -> like": 13,
  "fist -> no_gesture": 6,
  "fist -> ok": 15,
  "fist -> one": 11,
  "fist -> palm": 19,
  "fist -> peace": 14,
  "fist -> point": 12,
  "like -> call": 18,
  "like -> dislike": 18,
  "like -> fist": 11,
  "like -> like": 25,
  "like -> no_gesture": 8,
  "like -> ok": 6,
  "like -> one": 16,
  "like -> palm": 18,
  "like -> peace": 11,
  "like -> point": 19,
  "no_gesture -> call": 13,
  "no_gesture -> dislike": 10,
  "no_gesture -> fist": 12,
  "no_gesture -> like": 18,
  "no_gesture -> no_gesture": 56,
  "no_gesture -> ok": 6,
  "no_gesture -> one": 6,
  "no_gesture -> palm": 11,
  "no_gesture -> peace": 5,
  "no_gesture -> point": 13,
  "ok -> call": 16,
  "ok -> dislike": 11,
  "ok -> fist": 17,
  "ok -> like": 14,
  "ok -> no_gesture": 13,
  "ok -> ok": 20,
  "ok -> one": 14,
  "ok -> palm": 17,
  "ok -> peace": 15,
  "ok -> point": 13,
  "one -> call": 8,
  "one -> dislike": 12,
  "one -> fist": 22,
  "one -> like": 12,
  "one -> no_gesture": 7,
  "one -> ok": 12,
  "one -> one": 15,
  "one -> palm": 23,
  "one -> peace": 26,
  "one -> point": 13,
  "palm -> call": 17,
  "palm -> dislike": 8,
  "palm -> fist": 18,
  "palm -> like": 13,
  "palm -> no_gesture": 8,
  "palm -> ok": 13,
  "palm -> one": 18,
  "palm -> palm": 25,
  "palm -> peace": 19,
  "palm -> point": 11,
  "peace -> call": 11,
  "peace -> dislike": 13,
  "peace -> fist": 15,
  "peace -> like": 10,
  "peace -> no_gesture": 12,
  "peace -> ok": 9,
  "peace -> one": 20,
  "peace -> palm": 23,
  "peace -> peace": 20,
  "peace -> point": 17,
  "point -> call": 9,
  "point -> dislike": 15,
  "point -> fist": 9,
  "point -> like": 9,
  "point -> no_gesture": 21,
  "point -> ok": 7,
  "point -> one": 8,
  "point -> palm": 14,
  "point -> peace": 6,
  "point -> point": 52
 },
 "F1 by gesture": {
  "call": 0.3106796116504854,
  "dislike": 0.41566265060240964,
  "fist": 0.19333333333333333,
  "like": 0.1694915254237288,
  "no_gesture": 0.37209302325581395,
  "ok": 0.1556420233463035,
  "one": 0.10600706713780919,
  "palm": 0.15822784810126583,
  "peace": 0.1384083044982699,
  "point": 0.3270440251572327
 }
}
```

### teach

```text
metric                                           value    threshold   target  verdict  points
teach known accuracy                            0.0000  >= 0.45          0.8  FAIL      0.00
teach unknown accepted                          0.0000  <= 0.2          0.05  PASS*     0.00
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

Размеры файлов весов и порогов — `age.npz` 22.7 КиБ, `gestures.npz` 74.1 КиБ, `mood.npz` 30.0 КиБ, `teach.npz` 0.4 КиБ.

Источники, условия использования и состав обучения перечислены в [TRAINING.md](TRAINING.md).
