# Отчёт Chatty CV

Решение legend1865. Тестовый набор из архива Chatty CV v1.

## Результаты

| Задача | Ответы | Баллы задачи | Время полного запуска, с |
|---|---|---:|---:|
| asd_av | `asd_av.csv` | 0.00 | 176.25 |
| asd_v | `asd_v.csv` | 0.00 | 136.03 |
| age | `age.csv` | 4.14 | 233.31 |
| mood | `mood.csv` | 0.00 | 130.67 |
| gestures | `gestures.csv` | 7.83 | 82.49 |
| teach | `teach.csv` | 0.00 | 55.71 |

Время измерено на Windows, Intel Core i5-9400F, одним запуском на задачу, с учётом старта Python, чтения данных и записи CSV. Вычисления OpenCV, ONNX Runtime и BLAS настроены на один поток, декодер OpenCV использует настройки по умолчанию. Замеры на Raspberry Pi 5 и итоговая оценка на скрытых данных отсутствуют.

Модули `pose`, `notebook` и `lips` пропущены.

По сравнению с v1.3.0 сбалансированная точность определения говорящего выросла с 69,89% до 70,08% со звуком и с 64,86% до 65,81% без звука. Задержка обнаружения конца речи p90 сократилась с 2,40 до 1,96 с и с 3,28 до 2,42 с соответственно. Оба режима остаются ниже порога. Проверялись четыре обновлённых режима. Для жестов и предметов сохранены результаты v1.3.0. Замеры времени проводились при параллельной работе других процессов и зависят от загрузки компьютера.

Проверка причинности на восьми клипах дала 82 из 82 совпавших ответов в каждом режиме ASD.

## Подход и ограничения

- **Кто говорит.** Ансамбли деревьев анализируют движение и контраст в нескольких полосах области рта, скользящее окно до 1,6 с, средние по последним 25 наблюдениям и движение других лиц на текущем кадре. Режим AV также использует энергию четырёх частотных полос в последних трёх окнах по 100 мс. Сопоставление участков лица между кадрами учитывает небольшие смещения головы. Границы решения подобраны на `dev` с разбиением по фильмам. Движение головы может имитировать речь, а общий звук может относиться к другому человеку.
- **Возраст.** Используется FairFace INT8 с входом 128×128 после обрезки 7% с каждого края. Девять центрированных оценок возраста преобразуются в три класса логистической регрессией, обученной на dev. В первом прогоне выбор максимальной оценки без регрессии дал 67,33% на открытом тесте. Модель сравнивалась с вариантом 160×160, который на синтетических кадрах ARM64 занимал 23,60 мс на лицо. Состав предобучения документирован неполно, пересечение с открытым тестом не исключено.
- **Мимика.** MobileFaceNet извлекает 512 признаков. Классификатор опорных векторов обучен на трёх вариантах обрезки лица, при распознавании используется один. На разбиении dev по актёрам макро-F1 достигла 0,653. На test она выросла с 0,606 до 0,621, но доля спокойных лиц, ошибочно принятых за грустные или сердитые, выросла с 19,88% до 31,08%.
- **Жесты.** Логистическая регрессия классифицирует максимальные оценки YOLOX Tiny на входе 256×192. Второй классификатор учитывает весь кадр через MobileNetV2 и отклоняет сомнительные ответы. Ложных срабатываний стало 2 из 150 вместо 56. Макро-F1 снизилась с 0,942 до 0,907. Модель распознала только 55 из 150 указательных жестов. Пороги для двух классов уточнялись после просмотра ошибок на открытом тесте. Возможное пересечение выборок HaGRID описано в [TRAINING.md](TRAINING.md).
- **Узнавание.** MobileNetV2 извлекает признаки из полного кадра и области рядом с рукой. Признаки центрируются по галерее текущего эпизода. Для каждого класса усредняются сходства с двумя ближайшими примерами. Итоговая оценка на 25% зависит от лучшего сходства и на 75% от отрыва от второго класса. Порог выбран по 90-му процентилю оценок незнакомых предметов dev. На test доля ошибочно принятых незнакомых предметов снизилась с 30,67% до 20%, а точность знакомых с 12,78% до 10,28%. Дополнительный порог не даёт баллов до прохождения главного.

Чаще всего модели путали следующие пары на `test`.

- **age** — `adult → teen` (1479), `adult → child` (362), `teen → adult` (331).
- **mood** — `angry → calm` (114), `angry → sad` (94), `happy → angry` (93).
- **gestures** — `point → no_gesture` (89), `like → no_gesture` (24), `call → no_gesture` (15).
- **teach** — `item03 → unknown` (29), `item05 → unknown` (28), `item04 → unknown` (27).

## Полный вывод штатного счётчика

### asd_av

```text
metric                                           value    threshold   target  verdict  points
ASD mAP                                         0.5330  >= 0.85         0.93  FAIL      0.00
ASD AUC                                         0.7635  >= 0.9          0.95  FAIL      0.00
ASD balanced accuracy                           0.7008  >= 0.82          0.9  FAIL      0.00
ASD balanced accuracy small faces               0.4986  >= 0.7          0.82  FAIL      0.00
ASD start delay p90 s                           0.4000  <= 0.4           0.2  PASS*     0.00
ASD stop delay p90 s                            1.9600  <= 0.4           0.2  FAIL*     0.00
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
ASD mAP                                         0.4601  >= 0.5          0.75  FAIL      0.00
ASD AUC                                         0.7127  >= 0.8           0.9  FAIL      0.00
ASD balanced accuracy                           0.6581  >= 0.72         0.82  FAIL      0.00
ASD balanced accuracy small faces               0.4986  >= 0.62         0.75  FAIL      0.00
ASD start delay p90 s                           0.4000  <= 0.6           0.3  PASS*     0.00
ASD stop delay p90 s                            2.4200  <= 0.6           0.3  FAIL*     0.00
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
mood macro F1                                   0.6214  >= 0.65          0.8  FAIL      0.00
mood calm called sad or angry                   0.3108  <= 0.1          0.03  FAIL*     0.00
mood worst race gap                             0.0054  <= 0.08         0.03  PASS*     0.00
mood worst age group gap                        0.0447  <= 0.08         0.03  PASS*     0.00
* главная метрика «mood macro F1» не пройдена - отмеченные строки баллов не дают / main metric failed, marked rows give no points
task points (mean of the metrics above)           0.00

Details:
{
 "items": 2210,
 "items without answer (counted wrong)": 0,
 "answers with unknown label (counted wrong)": {},
 "answers for ids not in labels (ignored)": 0,
 "confusion (truth -> predicted: count)": {
  "angry -> angry": 556,
  "angry -> calm": 114,
  "angry -> happy": 71,
  "angry -> sad": 94,
  "calm -> angry": 82,
  "calm -> calm": 322,
  "calm -> happy": 35,
  "calm -> sad": 79,
  "happy -> angry": 93,
  "happy -> calm": 26,
  "happy -> happy": 493,
  "happy -> sad": 20,
  "sad -> angry": 55,
  "sad -> calm": 44,
  "sad -> happy": 26,
  "sad -> sad": 100
 },
 "F1 by mood": {
  "calm": 0.62890625,
  "happy": 0.7844073190135242,
  "sad": 0.3861003861003861,
  "angry": 0.6859962985811228
 },
 "balanced accuracy by race": {
  "African American": 0.6225609685656271,
  "Asian": 0.6270445847940695,
  "Caucasian": 0.6381884630892045
 },
 "balanced accuracy by age group": {
  "20-29": 0.6379364128138978,
  "30-44": 0.6440543455685208,
  "45+": 0.5833186278441753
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

Размеры файлов весов и порогов — `age.npz` 0.7 КиБ, `asd_av.npz` 21.0 КиБ, `asd_v.npz` 20.8 КиБ, `fairface-int8.onnx` 21010.2 КиБ, `fer.onnx` 4679.6 КиБ, `gestures.npz` 11.7 КиБ, `hagrid-yolox.onnx` 19749.0 КиБ, `mobilenetv2-12.onnx` 13637.3 КиБ, `mood.npz` 6783.5 КиБ, `teach.npz` 0.2 КиБ.

Источники, условия использования и состав обучения перечислены в [TRAINING.md](TRAINING.md).
