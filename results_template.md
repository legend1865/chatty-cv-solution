# Отчёт Chatty CV

Решение legend1865. Тестовый набор из архива Chatty CV v1.

## Результаты

| Задача | Ответы | Баллы задачи | Время полного запуска, с |
|---|---|---:|---:|
| asd_av | `asd_av.csv` | 0.00 | 113.09 |
| asd_v | `asd_v.csv` | 0.00 | 127.08 |
| age | `age.csv` | 0.00 | 128.01 |
| mood | `mood.csv` | 0.00 | 59.31 |
| gestures | `gestures.csv` | 6.02 | 52.75 |
| teach | `teach.csv` | 0.00 | 45.94 |

Время измерено на Windows, Intel Core i5-9400F, одним запуском на задачу, с учётом старта Python, чтения данных и записи CSV. Вычисления OpenCV, ONNX Runtime и BLAS настроены на один поток, декодер OpenCV использует настройки по умолчанию. Замеры на Raspberry Pi 5 и итоговая оценка на скрытых данных отсутствуют.

Модули `pose`, `notebook` и `lips` пропущены.

По сравнению с релизом v1.0.0 сбалансированная точность ASD выросла с 65,19% до 68,58% в режиме AV и с 58,68% до 64,11% в режиме V. В режиме AV точность на маленьких лицах снизилась с 51,37% до 49,94%, а задержка остановки p90 выросла с 1,2 до 1,8 с. Ни один из режимов не прошёл главный порог качества.

Проверка причинности на восьми клипах дала 82 из 82 совпавших ответов в каждом режиме ASD.

## Подход и ограничения

- **Кто говорит.** Ансамбли деревьев анализируют движение и контраст в нескольких полосах области рта, историю дорожки до 1,6 с и движение других лиц на текущем кадре. Режим AV также использует энергию четырёх частотных полос в последних трёх окнах по 100 мс. Границы решения подобраны на `dev` с разбиением по фильмам. Движение головы может имитировать речь, а общий звук может относиться к другому человеку.
- **Возраст и мимика.** Сбалансированная логистическая регрессия использует градиенты HOG и уменьшенное изображение с выровненной яркостью. Возраст дополнительно использует признаки MobileNetV2 на входе 96×96. Эксперимент с такими же признаками для мимики дал на `test` macro-F1 0,514 против 0,538 у HOG. Для мимики сохранена прежняя модель.
- **Жесты.** YOLOX Tiny оценивает наличие рук и жестов по изображению 256×192. На максимальных оценках детектора обучена логистическая регрессия под классы задания, включая отсутствие жеста. В эксперименте на отложенной части `dev` макро-F1 достигла 0,838. Возможное пересечение внешнего предобучения с `test` описано в [TRAINING.md](TRAINING.md).
- **Узнавание.** MobileNetV2 извлекает признаки из полного кадра и области рядом с рукой. Признаки центрируются по галерее текущего эпизода. Решение использует ближайший пример каждого класса и отрыв двух лучших классов. На `dev` точность знакомых предметов выросла с 17,2% до 18,9% при принятии не более 20% незнакомых.

Чаще всего модели путали следующие пары на `test`.

- **age** — `adult → teen` (1246), `teen → adult` (566), `adult → child` (468).
- **mood** — `happy → angry` (142), `calm → angry` (116), `angry → sad` (97).
- **gestures** — `no_gesture → point` (43), `point → no_gesture` (20), `point → like` (9).
- **teach** — `item11 → unknown` (25), `item02 → unknown` (24), `item06 → unknown` (24).

## Полный вывод штатного счётчика

### asd_av

```text
metric                                           value    threshold   target  verdict  points
ASD mAP                                         0.5179  >= 0.85         0.93  FAIL      0.00
ASD AUC                                         0.7555  >= 0.9          0.95  FAIL      0.00
ASD balanced accuracy                           0.6858  >= 0.82          0.9  FAIL      0.00
ASD balanced accuracy small faces               0.4994  >= 0.7          0.82  FAIL      0.00
ASD start delay p90 s                           0.4000  <= 0.4           0.2  FAIL*     0.00
ASD stop delay p90 s                            1.8000  <= 0.4           0.2  FAIL*     0.00
ASD missed speech segments                      0.1846  <= 0.1          0.03  FAIL*     0.00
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
ASD mAP                                         0.4273  >= 0.5          0.75  FAIL      0.00
ASD AUC                                         0.6938  >= 0.8           0.9  FAIL      0.00
ASD balanced accuracy                           0.6411  >= 0.72         0.82  FAIL      0.00
ASD balanced accuracy small faces               0.4991  >= 0.62         0.75  FAIL      0.00
ASD start delay p90 s                           0.4000  <= 0.6           0.3  PASS*     0.00
ASD stop delay p90 s                            2.8000  <= 0.6           0.3  FAIL*     0.00
ASD missed speech segments                      0.2205  <= 0.25          0.1  PASS*     0.00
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
age recall child                                0.6064  >= 0.85         0.95  FAIL*     0.00
age recall teen                                 0.3395  >= 0.4           0.7  FAIL*     0.00
age recall adult                                0.7914  >= 0.9          0.97  FAIL*     0.00
age balanced accuracy                           0.5791  >= 0.68         0.85  FAIL      0.00
age worst race gap                              0.0182  <= 0.05         0.02  PASS*     0.00
* главная метрика «age balanced accuracy» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "items": 10954,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "adult -> adult": 6504,
  "adult -> child": 468,
  "adult -> teen": 1246,
  "child -> adult": 263,
  "child -> child": 943,
  "child -> teen": 349,
  "teen -> adult": 566,
  "teen -> child": 214,
  "teen -> teen": 401
 },
 "balanced accuracy by race": {
  "Black": 0.5617392325925376,
  "East Asian": 0.5609133263882745,
  "Indian": 0.5702259818179122,
  "Latino_Hispanic": 0.5823100545787878,
  "Middle Eastern": 0.5827184403042001,
  "Southeast Asian": 0.5874854474936294,
  "White": 0.577444931353027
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
gestures macro F1                               0.9420  >= 0.9          0.97  PASS      8.40
gesture palm stop F1                            0.9865  >= 0.95         0.99  PASS      9.65
gestures false on no_gesture                    0.3733  <= 0.02        0.005  FAIL      0.00
task points (mean of the metrics above)           6.02

Details:
{
 "items": 1500,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "call -> call": 148,
  "call -> no_gesture": 2,
  "dislike -> dislike": 146,
  "dislike -> no_gesture": 1,
  "dislike -> point": 3,
  "fist -> fist": 148,
  "fist -> one": 1,
  "fist -> point": 1,
  "like -> call": 1,
  "like -> like": 138,
  "like -> no_gesture": 6,
  "like -> point": 5,
  "no_gesture -> call": 5,
  "no_gesture -> dislike": 2,
  "no_gesture -> like": 4,
  "no_gesture -> no_gesture": 94,
  "no_gesture -> ok": 2,
  "no_gesture -> point": 43,
  "ok -> fist": 1,
  "ok -> no_gesture": 2,
  "ok -> ok": 144,
  "ok -> point": 3,
  "one -> fist": 3,
  "one -> no_gesture": 2,
  "one -> one": 142,
  "one -> point": 3,
  "palm -> call": 1,
  "palm -> no_gesture": 1,
  "palm -> ok": 2,
  "palm -> palm": 146,
  "peace -> no_gesture": 2,
  "peace -> one": 1,
  "peace -> peace": 147,
  "point -> call": 1,
  "point -> fist": 1,
  "point -> like": 9,
  "point -> no_gesture": 20,
  "point -> point": 119
 },
 "F1 by gesture": {
  "call": 0.9673202614379085,
  "dislike": 0.9798657718120806,
  "fist": 0.976897689768977,
  "like": 0.9169435215946844,
  "no_gesture": 0.6714285714285714,
  "ok": 0.9664429530201343,
  "one": 0.9659863945578231,
  "palm": 0.9864864864864865,
  "peace": 0.98989898989899,
  "point": 0.72782874617737
 }
}
```

### teach

```text
metric                                           value    threshold   target  verdict  points
teach known accuracy                            0.1278  >= 0.45          0.8  FAIL      0.00
teach unknown accepted                          0.3067  <= 0.2          0.05  FAIL*     0.00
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

Размеры файлов весов и порогов — `age.npz` 36.8 КиБ, `asd_av.npz` 20.5 КиБ, `asd_v.npz` 20.3 КиБ, `gestures.npz` 1.5 КиБ, `hagrid-yolox.onnx` 19749.0 КиБ, `mobilenetv2-12.onnx` 13637.3 КиБ, `mood.npz` 30.0 КиБ, `teach.npz` 0.6 КиБ.

Источники, условия использования и состав обучения перечислены в [TRAINING.md](TRAINING.md).
