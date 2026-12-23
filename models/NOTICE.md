# MobileNetV2

`mobilenetv2-12.onnx` is the unmodified MobileNetV2 model from ONNX Model Zoo, distributed under Apache License 2.0. [Source and attribution](https://huggingface.co/onnxmodelzoo/mobilenetv2-12)

## FairFace

`fairface-int8.onnx` is adapted from [livinNector/fairface](https://huggingface.co/livinNector/fairface/tree/ccd052379f4566a86e27e7cc7a126faf5441a203), marked MIT by the publisher. We removed output postprocessing, enabled variable input size and quantized the network with ONNX Runtime. Only age scores are used. The publisher does not document the original training split.

## MobileFaceNet

`fer.onnx` is the unmodified [OpenCV Zoo facial_expression_recognition_mobilefacenet_2022july.onnx](https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition), licensed under Apache 2.0.

## YOLOX Tiny

`hagrid-yolox.onnx` is Christian Mills’s unmodified YOLOX Tiny model trained on HaGRID Sample 30K 384p. Its model card specifies the MIT license. [Model weights](https://huggingface.co/cj-mills/yolox-hagrid-onnx)

## Silero VAD

`silero-vad.onnx` is the unmodified [Silero VAD v5.1.2 ONNX model](https://github.com/snakers4/silero-vad/blob/v5.1.2/src/silero_vad/data/silero_vad.onnx) distributed by the Silero Team under the MIT license. See LICENSE-MIT-Silero.txt.

## Light-ASD

`light-visual.onnx` is adapted from [Light-ASD, pretrain_AVA_CVPR.model](https://github.com/Junhua-Liao/Light-ASD/blob/ed38c232de5efe0261dbd68627c0ade7cdfe14eb/weight/pretrain_AVA_CVPR.model), copyright (c) 2023 Liao Junhua. See LICENSE-MIT-Light-ASD.txt. The export keeps the visual encoder and visual classification head, folds batch normalization and expresses the separable 3D convolutions as 2D operations.
