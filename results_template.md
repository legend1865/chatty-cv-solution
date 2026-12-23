# Отчёт Chatty CV

Решение legend1865. Тестовый набор из архива Chatty CV v1.

## Результаты

| Задача | Ответы | Баллы задачи | Время обработки, с |
|---|---|---:|---:|
| asd_av | `asd_av.csv` | 7.17 | 1222.92 |
| asd_v | `asd_v.csv` | 6.81 | 1195.71 |
| age | `age.csv` | 4.14 | 233.31 |
| mood | `mood.csv` | 4.25 | 44.40 |
| gestures | `gestures.csv` | 7.83 | 82.49 |
| teach | `teach.csv` | 0.00 | 55.71 |

Сбалансированная точность определения говорящего на открытом тесте выросла с 77,75% до 85,45% в режиме AV и с 66,44% до 79,24% в режиме V. Оба основных порога пройдены. Готовые веса Light-ASD обучены на AVA-ActiveSpeaker и могли видеть открытые тестовые фильмы. Оценка справочная, результат на скрытых данных неизвестен.

Ограничения по задержке распознавания конца речи не выполнены. Девяностый процентиль составил 1,4 с со звуком и 2,2 с без звука. На лицах шириной менее 60 пикселей режим V достиг 61,68% при пороге 62%.

Время измерено на Windows, Intel Core i5-9400F. Для ASD указана сумма двух этапов — извлечение признаков с чтением всех клипов и применение обученного классификатора с записью CSV. Обработка каждого режима проводилась отдельно, режим V не читал звук. Задачи выполнялись параллельно, поэтому эти замеры зависят от загрузки компьютера. Общая длительность клипов 2880 с. Расчёты OpenCV, ONNX Runtime и BLAS настроены на один поток, декодер OpenCV использует настройки по умолчанию. Замеров на Raspberry Pi 5 нет. Остальные результаты и времена перенесены из v1.5.0 без изменения моделей.

Модули `pose`, `notebook` и `lips` пропущены.

Проверка допустимой задержки на восьми клипах при замене будущих данных дала 82 из 82 совпавших ответов в каждом режиме ASD.

## Подход и ограничения

- **Кто говорит.** Визуальный модуль Light-ASD анализирует 12 кадров лица 96×96. В деревья передаются разности оценок двух классов и сводные показатели последних шести наблюдений. Дополнительно используются движение и контраст рта, история лица и сравнение с другими лицами. В режиме AV добавляются спектральные признаки и вероятности речи Silero VAD. Модель использует до четырёх последующих кадров и до 180 мс звука после момента решения. На открытом тесте максимальное опережение по видео составило 187,4 мс при разрешённых 200 мс. Пороги выбраны по четырём разбиениям dev по фильмам. На них получено 85,85% со звуком и 82,58% без звука. Добавление 128 промежуточных признаков Light-ASD дало менее 0,1 п. п. прироста без звука и ухудшило результат со звуком, поэтому они исключены.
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
ASD mAP                                         0.8591  >= 0.85         0.93  PASS      6.45
ASD AUC                                         0.9357  >= 0.9          0.95  PASS      8.86
ASD balanced accuracy                           0.8545  >= 0.82          0.9  PASS      7.72
ASD balanced accuracy small faces               0.7185  >= 0.7          0.82  PASS      6.62
ASD start delay p90 s                           0.2000  <= 0.4           0.2  PASS     10.00
ASD stop delay p90 s                            1.4000  <= 0.4           0.2  FAIL      0.00
ASD missed speech segments                      0.0205  <= 0.1          0.03  PASS     10.54
task points (mean of the metrics above)           7.17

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
ASD mAP                                         0.7804  >= 0.5          0.75  PASS     10.49
ASD AUC                                         0.8814  >= 0.8           0.9  PASS      9.25
ASD balanced accuracy                           0.7924  >= 0.72         0.82  PASS      8.89
ASD balanced accuracy small faces               0.6168  >= 0.62         0.75  FAIL      0.00
ASD start delay p90 s                           0.4000  <= 0.6           0.3  PASS      8.67
ASD stop delay p90 s                            2.2000  <= 0.6           0.3  FAIL      0.00
ASD missed speech segments                      0.0872  <= 0.25          0.1  PASS     10.34
task points (mean of the metrics above)           6.81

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

Размеры файлов весов и порогов — `age.npz` 0.7 КиБ, `asd_av.npz` 20.9 КиБ, `asd_v.npz` 20.7 КиБ, `fairface-int8.onnx` 21010.2 КиБ, `fer.onnx` 4679.6 КиБ, `gestures.npz` 11.7 КиБ, `hagrid-yolox.onnx` 19749.0 КиБ, `light-visual.onnx` 2135.1 КиБ, `mobilenetv2-12.onnx` 13637.3 КиБ, `mood.npz` 18098.6 КиБ, `silero-vad.onnx` 2273.0 КиБ, `teach.npz` 0.2 КиБ.

Источники, условия использования и состав обучения перечислены в [TRAINING.md](TRAINING.md).
