# Object Detection

## Object Detection
Computer Vision은 컴퓨터가 이미지나 영상으로부터 의미 있는 정보를 추출하고 이해하는 기술이다. 대표적으로는 Classification(분류), Object Detection(객체 탐지), Segmentation(분할)이 있다.

그 중 Object Detection은 Classification과 Localization을 함께 수행한다. Classification이 이미지 전체에 하나의 라벨을 붙인다면, Object Detection은 이미지 안의 여러 객체 각각에 대해 "어떤 객체인지"와 "어디에 있는지"를 알아낸다. Segmentation이 객체의 영역을 픽셀 단위로 구분한다면, Object Detection은 Bounding Box 단위로 객체의 위치를 표현한다.

입력은 이미지이고, 출력은 객체마다 Bounding Box, Class, Confidence Score를 포함하는 탐지 결과들의 집합이다.

객체가 작으면 추출할 수 있는 시각적 정보가 제한되고, 다른 물체에 가려지면 객체의 일부만 관찰되며, 배경이 복잡하면 객체와 배경을 구분하기 어려워져 탐지 성능이 떨어질 수 있다.

## Bounding Box, IoU


## Confidence Score


## Precision, Recall, mAP


## NMS

