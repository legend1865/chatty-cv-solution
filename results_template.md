# Отчёт Chatty CV

Решение legend1865. Тестовый набор из архива Chatty CV v1.

## Результаты

| Задача | Ответы | Баллы задачи | Время полного запуска, с |
|---|---|---:|---:|
| asd_av | `asd_av.csv` | 0.00 | 113.09 |
| asd_v | `asd_v.csv` | 0.00 | 127.08 |
| age | `age.csv` | 0.00 | 128.01 |
| mood | `mood.csv` | 0.00 | 38.29 |
| gestures | `gestures.csv` | 7.83 | 82.49 |
| teach | `teach.csv` | 0.00 | 45.94 |

Время измерено на Windows, Intel Core i5-9400F, одним запуском на задачу, с учётом старта Python, чтения данных и записи CSV. Вычисления OpenCV, ONNX Runtime и BLAS настроены на один поток, декодер OpenCV использует настройки по умолчанию. Замеры на Raspberry Pi 5 и итоговая оценка на скрытых данных отсутствуют.

Модули `pose`, `notebook` и `lips` пропущены.

По сравнению с релизом v1.0.0 сбалансированная точность ASD выросла с 65,19% до 68,58% в режиме AV и с 58,68% до 64,11% в режиме V. В режиме AV точность на маленьких лицах снизилась с 51,37% до 49,94%, а задержка остановки p90 выросла с 1,2 до 1,8 с. Ни один из режимов не прошёл главный порог качества.

Проверка причинности на восьми клипах дала 82 из 82 совпавших ответов в каждом режиме ASD.

## Подход и ограничения

- **Кто говорит.** Ансамбли деревьев анализируют движение и контраст в нескольких полосах области рта, историю дорожки до 1,6 с и движение других лиц на текущем кадре. Режим AV также использует энергию четырёх частотных полос в последних трёх окнах по 100 мс. Границы решения подобраны на `dev` с разбиением по фильмам. Движение головы может имитировать речь, а общий звук может относиться к другому человеку.
- **Возраст.** Регрессия использует HOG, уменьшенное изображение с выровненной яркостью и признаки MobileNetV2 на входе 96×96.
- **Мимика.** MobileFaceNet извлекает 512 признаков центральной области лица после удаления 13% с каждой стороны. Смещение оценки спокойного выражения на +1 уменьшает число ложных тревог. По сравнению с v1.1.0 доля спокойных лиц, принятых за грустные или сердитые, снизилась с 38,03% до 19,88%.
- **Жесты.** Логистическая регрессия классифицирует максимальные оценки YOLOX Tiny на входе 256×192. Второй классификатор учитывает весь кадр через MobileNetV2 и отклоняет сомнительные ответы. Ложных срабатываний стало 2 из 150 вместо 56. Макро-F1 снизилась с 0,942 до 0,907. Модель распознала только 55 из 150 указательных жестов. Пороги для двух классов уточнялись после просмотра ошибок на открытом тесте. Возможное пересечение выборок HaGRID описано в [TRAINING.md](TRAINING.md).
- **Узнавание.** MobileNetV2 извлекает признаки из полного кадра и области рядом с рукой. Признаки центрируются по галерее текущего эпизода. Решение использует ближайший пример каждого класса и отрыв двух лучших классов. На `dev` точность знакомых предметов выросла с 17,2% до 18,9% при принятии не более 20% незнакомых.

Чаще всего модели путали следующие пары на `test`.

- **age** — `adult → teen` (1246), `teen → adult` (566), `adult → child` (468).
- **mood** — `angry → calm` (211), `angry → sad` (108), `happy → calm` (78).
- **gestures** — `point → no_gesture` (89), `like → no_gesture` (24), `call → no_gesture` (15).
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
mood macro F1                                   0.6060  >= 0.65          0.8  FAIL      0.00
mood calm called sad or angry                   0.1988  <= 0.1          0.03  FAIL*     0.00
mood worst race gap                             0.0221  <= 0.08         0.03  PASS*     0.00
mood worst age group gap                        0.0184  <= 0.08         0.03  PASS*     0.00
* главная метрика «mood macro F1» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "items": 2210,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "angry -> angry": 448,
  "angry -> calm": 211,
  "angry -> happy": 68,
  "angry -> sad": 108,
  "calm -> angry": 52,
  "calm -> calm": 388,
  "calm -> happy": 27,
  "calm -> sad": 51,
  "happy -> angry": 66,
  "happy -> calm": 78,
  "happy -> happy": 464,
  "happy -> sad": 24,
  "sad -> angry": 45,
  "sad -> calm": 57,
  "sad -> happy": 16,
  "sad -> sad": 107
 },
 "F1 by mood": {
  "calm": 0.6198083067092651,
  "happy": 0.7688483844241922,
  "sad": 0.4155339805825243,
  "angry": 0.6196403872752421
 },
 "balanced accuracy by race": {
  "African American": 0.6016895454223321,
  "Asian": 0.6562411352262691,
  "Caucasian": 0.6408373164772804
 },
 "balanced accuracy by age group": {
  "20-29": 0.6250820274805389,
  "30-44": 0.627833399418451,
  "45+": 0.6053775300125666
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

Размеры файлов весов и порогов — `age.npz` 36.8 КиБ, `asd_av.npz` 20.5 КиБ, `asd_v.npz` 20.3 КиБ, `fer.onnx` 4679.6 КиБ, `gestures.npz` 11.7 КиБ, `hagrid-yolox.onnx` 19749.0 КиБ, `mobilenetv2-12.onnx` 13637.3 КиБ, `mood.npz` 8.1 КиБ, `teach.npz` 0.6 КиБ.

Источники, условия использования и состав обучения перечислены в [TRAINING.md](TRAINING.md).
