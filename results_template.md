# Отчёт Chatty CV

Решение legend1865. Тестовый набор из архива Chatty CV v1.

## Результаты

| Задача | Ответы | Баллы задачи | Время полного запуска, с |
|---|---|---:|---:|
| asd_av | `asd_av.csv` | 0.00 | 93.81 |
| asd_v | `asd_v.csv` | 0.00 | 85.76 |
| age | `age.csv` | 0.00 | 227.36 |
| mood | `mood.csv` | 0.00 | 59.31 |
| gestures | `gestures.csv` | 0.00 | 244.30 |
| teach | `teach.csv` | 0.00 | 92.53 |

Время измерено на Windows, Intel Core i5-9400F, одним запуском на задачу, с учётом старта Python, чтения данных и записи CSV. OpenCV и BLAS настроены на один поток, декодер OpenCV использует настройки по умолчанию. Замеры на Raspberry Pi 5 и итоговая оценка на скрытых данных отсутствуют.

Модули `pose`, `notebook` и `lips` пропущены.

Проверка причинности штатным сравнением на восьми тестовых клипах дала 82 из 82 совпавших ответов в каждом режиме ASD. Образ `linux/arm64` прошёл офлайн-проверку запуска всех шести режимов на синтетических входах в GitHub Actions.

## Подход и ограничения

- **Кто говорит.** На текущем кадре вырезается рамка лица. Признаки описывают недавнее движение в области рта относительно верхней части лица, контраст и размер. Вариант AV дополняется энергией четырёх частотных полос в трёх последних окнах по 100 мс. Логистическая регрессия обучена отдельно для каждого варианта. Движение головы может имитировать речь, а общий звук может относиться к другому человеку.
- **Возраст и мимика.** Локальные градиенты HOG и уменьшенное изображение с выровненной яркостью подаются в сбалансированную логистическую регрессию. Модель мимики валидируется на актёрских выражениях из задания.
- **Жесты.** Логистическая регрессия на признаках MobileNetV2 из кадра и области рядом с рукой. На внутренней выборке из `dev` макро-F1 составила 0,515 против 0,206 у HOG без отражений при сравнении. Мелкие руки и фон продолжают затруднять классификацию.
- **Узнавание.** MobileNetV2 извлекает признаки из полного кадра и области рядом с рукой, которую выделяет цветовая маска. Метка определяется по среднему сходству двух лучших примеров класса и отрыву от следующего класса. Пороги выбраны по `dev` с ограничением на долю принятых незнакомых предметов. На `dev` признаки MobileNetV2 дали 17,2% точности на знакомых предметах против 3,1% у гистограмм цвета и HOG.

Чаще всего модели путали следующие пары на `test`.

- **age** — `adult → teen` (1653), `adult → child` (960), `teen → adult` (485).
- **mood** — `happy → angry` (142), `calm → angry` (116), `angry → sad` (97).
- **gestures** — `peace → one` (33), `one → peace` (28), `palm → ok` (27).
- **teach** — `unknown → item07` (26), `item04 → unknown` (24), `item06 → unknown` (23).

## Полный вывод штатного счётчика

### asd_av

```text
metric                                           value    threshold   target  verdict  points
ASD mAP                                         0.4623  >= 0.85         0.93  FAIL      0.00
ASD AUC                                         0.7098  >= 0.9          0.95  FAIL      0.00
ASD balanced accuracy                           0.6519  >= 0.82          0.9  FAIL      0.00
ASD balanced accuracy small faces               0.5137  >= 0.7          0.82  FAIL      0.00
ASD start delay p90 s                           0.5600  <= 0.4           0.2  FAIL*     0.00
ASD stop delay p90 s                            1.2000  <= 0.4           0.2  FAIL*     0.00
ASD missed speech segments                      0.1641  <= 0.1          0.03  FAIL*     0.00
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
ASD mAP                                         0.4001  >= 0.5          0.75  FAIL      0.00
ASD AUC                                         0.6585  >= 0.8           0.9  FAIL      0.00
ASD balanced accuracy                           0.5868  >= 0.72         0.82  FAIL      0.00
ASD balanced accuracy small faces               0.4965  >= 0.62         0.75  FAIL      0.00
ASD start delay p90 s                           1.0000  <= 0.6           0.3  FAIL*     0.00
ASD stop delay p90 s                            3.1600  <= 0.6           0.3  FAIL*     0.00
ASD missed speech segments                      0.3692  <= 0.25          0.1  FAIL*     0.00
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
gestures macro F1                               0.4714  >= 0.9          0.97  FAIL      0.00
gesture palm stop F1                            0.4319  >= 0.95         0.99  FAIL      0.00
gestures false on no_gesture                    0.1933  <= 0.02        0.005  FAIL*     0.00
* главная метрика «gestures macro F1» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "items": 1500,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "call -> call": 84,
  "call -> dislike": 14,
  "call -> fist": 4,
  "call -> like": 9,
  "call -> no_gesture": 7,
  "call -> ok": 7,
  "call -> one": 10,
  "call -> palm": 3,
  "call -> peace": 7,
  "call -> point": 5,
  "dislike -> call": 11,
  "dislike -> dislike": 83,
  "dislike -> fist": 9,
  "dislike -> like": 12,
  "dislike -> no_gesture": 4,
  "dislike -> ok": 3,
  "dislike -> one": 10,
  "dislike -> palm": 6,
  "dislike -> peace": 5,
  "dislike -> point": 7,
  "fist -> call": 8,
  "fist -> dislike": 7,
  "fist -> fist": 90,
  "fist -> like": 3,
  "fist -> no_gesture": 1,
  "fist -> ok": 9,
  "fist -> one": 17,
  "fist -> palm": 3,
  "fist -> peace": 7,
  "fist -> point": 5,
  "like -> call": 21,
  "like -> dislike": 10,
  "like -> fist": 3,
  "like -> like": 65,
  "like -> no_gesture": 7,
  "like -> ok": 6,
  "like -> one": 8,
  "like -> palm": 12,
  "like -> peace": 8,
  "like -> point": 10,
  "no_gesture -> call": 7,
  "no_gesture -> dislike": 4,
  "no_gesture -> like": 5,
  "no_gesture -> no_gesture": 121,
  "no_gesture -> ok": 1,
  "no_gesture -> one": 4,
  "no_gesture -> palm": 1,
  "no_gesture -> peace": 2,
  "no_gesture -> point": 5,
  "ok -> call": 6,
  "ok -> dislike": 7,
  "ok -> fist": 13,
  "ok -> like": 8,
  "ok -> no_gesture": 2,
  "ok -> ok": 52,
  "ok -> one": 18,
  "ok -> palm": 25,
  "ok -> peace": 15,
  "ok -> point": 4,
  "one -> call": 7,
  "one -> dislike": 5,
  "one -> fist": 23,
  "one -> like": 6,
  "one -> ok": 7,
  "one -> one": 47,
  "one -> palm": 18,
  "one -> peace": 28,
  "one -> point": 9,
  "palm -> call": 9,
  "palm -> dislike": 4,
  "palm -> fist": 6,
  "palm -> like": 3,
  "palm -> no_gesture": 3,
  "palm -> ok": 27,
  "palm -> one": 12,
  "palm -> palm": 65,
  "palm -> peace": 19,
  "palm -> point": 2,
  "peace -> call": 3,
  "peace -> dislike": 2,
  "peace -> fist": 10,
  "peace -> like": 9,
  "peace -> ok": 25,
  "peace -> one": 33,
  "peace -> palm": 16,
  "peace -> peace": 48,
  "peace -> point": 4,
  "point -> call": 6,
  "point -> dislike": 3,
  "point -> fist": 3,
  "point -> like": 9,
  "point -> no_gesture": 17,
  "point -> ok": 1,
  "point -> one": 6,
  "point -> palm": 2,
  "point -> peace": 3,
  "point -> point": 100
 },
 "F1 by gesture": {
  "call": 0.5384615384615384,
  "dislike": 0.5743944636678201,
  "fist": 0.5787781350482315,
  "like": 0.4659498207885305,
  "no_gesture": 0.7756410256410257,
  "ok": 0.3611111111111111,
  "one": 0.2984126984126984,
  "palm": 0.4318936877076412,
  "peace": 0.3287671232876712,
  "point": 0.6644518272425249
 }
}
```

### teach

```text
metric                                           value    threshold   target  verdict  points
teach known accuracy                            0.1222  >= 0.45          0.8  FAIL      0.00
teach unknown accepted                          0.3467  <= 0.2          0.05  FAIL*     0.00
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

Размеры файлов весов и порогов — `age.npz` 22.7 КиБ, `asd_av.npz` 0.7 КиБ, `asd_v.npz` 0.6 КиБ, `gestures.npz` 93.9 КиБ, `mobilenetv2-12.onnx` 13637.3 КиБ, `mood.npz` 30.0 КиБ, `teach.npz` 0.4 КиБ.

Источники, условия использования и состав обучения перечислены в [TRAINING.md](TRAINING.md).
