# Данные и веса

Классификаторы обучены на `dev` из архива Chatty CV v1. После просмотра ошибок на `test` усилена фильтрация для жестов `call` и `dislike`. Повторная оценка на этой выборке не является независимой.

| Задача | Источник и часть | Параметры |
|---|---|---|
| ASD | Фильмы и разметка из `data/asd/dev`, клипы собраны штатным скриптом. [AVA-ActiveSpeaker](https://sites.research.google/gr/ava/download/) | Два бинарных ансамбля деревьев. Порог выбран на фолдах `dev` с разделением по фильмам |
| Возраст | Преобразованные кадры из `data/age/dev` и предобучение на ImageNet ILSVRC 2012. [FairFace train](https://github.com/joojs/fairface) | Многоклассовая логистическая регрессия на HOG, уменьшенных изображениях и признаках MobileNetV2 opset 12 |
| Мимика | Актёры из `data/mood/dev`. [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | Логистическая регрессия на признаках [MobileFaceNet 2022july из OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition), Apache 2.0. Авторы приводят оценку на RAF-DB. Полный состав предобучения не подтверждён. |
| Жесты | Кадры из `data/gestures/dev`. Детектор предобучен на подмножестве HaGRID Sample 30K 384p с инициализацией весами COCO. [Описание обучения](https://christianjmills.com/posts/pytorch-train-object-detector-yolox-tutorial/) | Логистическая регрессия на оценках жестов от YOLOX Tiny. [Веса и лицензия MIT](https://huggingface.co/cj-mills/yolox-hagrid-onnx) |
| Узнавание | Эпизод из `data/teach/dev` и предобучение на ImageNet ILSVRC 2012. [CORe50](https://vlomonaco.github.io/core50/index.html) | MobileNetV2 opset 12 из ONNX Model Zoo, Apache 2.0. Примеры объектов извлекаются заново из `input/train` при каждом запуске. [Карточка весов](https://huggingface.co/onnxmodelzoo/mobilenetv2-12) |

Для мимики сравнивались варианты обрезки и смещения класса `calm` на пяти разбиениях `dev` по актёрам. Для жестов второй классификатор объединяет нормированные признаки MobileNetV2 (те же веса ImageNet, что для предметов) и оценки YOLOX. За основу взяты оценки на пяти разбиениях `dev` без зеркальных копий. Для основных классификаторов стандартизация свёрнута в веса и смещения при экспорте.

В v1.3.0 для возраста использованы 6000 исходных кадров без зеркальных копий. Коэффициент C выбран на стратифицированном разбиении 75/25 с random_state=42. Для ASD использованы четыре разбиения GroupKFold по фильмам. Для узнавания порог отказа рассчитан по незнакомым предметам из `dev`. Эксперименты с [Intel retail-0013](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/intel/age-gender-recognition-retail-0013) и [DINOv2 Small](https://huggingface.co/Xenova/dinov2-small) проводились только на `dev`. Эти веса и их признаки в итоговое решение не вошли.

Подмножество внешнего детектора и выборки жестов из задания происходят из HaGRID. Независимость этих выборок по исходным кадрам и людям не установлена, поэтому результат жестов на `test` нужно считать ориентировочным.

Условия исходных данных приведены в `LICENSES.md` из архива. Организатор указывает CC BY 4.0 для разметки AVA, FairFace и CORe50, ODbL/DbCL для CREMA-D, а для HaGRIDv2 — собственные условия с атрибуцией и ShareAlike. Исходные фильмы AVA распространяются отдельно от разметки. Для переноса решения в коммерческий продукт потребуется отдельно проверить условия исходных видео и применимость лицензий к используемым весам и материалам.
