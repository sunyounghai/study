# Object Detection

## Object Detection
Computer Vision은 컴퓨터가 이미지나 영상으로부터 의미 있는 정보를 추출하고 이해하는 기술이다. 대표적으로는 Classification(분류), Object Detection(객체 탐지), Segmentation(분할)이 있다.

그 중 Object Detection은 Classification과 Localization을 함께 수행한다. Classification이 이미지 전체에 하나의 라벨을 붙인다면, Object Detection은 이미지 안의 여러 객체 각각에 대해 "어떤 객체인지"와 "어디에 있는지"를 알아낸다. Segmentation이 객체의 영역을 픽셀 단위로 구분한다면, Object Detection은 Bounding Box 단위로 객체의 위치를 표현한다.

입력은 이미지이고, 출력은 객체마다 Bounding Box, Class, Confidence Score를 포함하는 탐지 결과들의 집합이다.

객체가 작으면 추출할 수 있는 시각적 정보가 제한되고, 다른 물체에 가려지면 객체의 일부만 관찰되며, 배경이 복잡하면 객체와 배경을 구분하기 어려워져 탐지 성능이 떨어질 수 있다.

## Bounding Box, IoU
Bounding Box는 탐지된 객체를 감싸는 가장 작은 직사각형으로 이미지 내 객체의 위치와 크기를 나타낸다. 4개의 숫자로 표현하며, 대표적인 표현 방식은 두 가지이다. 하나는 좌상단과 우하단의 모서리 좌표 (x1, y1, x2, y2)로 나타내는 방식이고, 다른 하나는 중심 좌표와 크기 (cx, cy, w, h)로 나타내는 방식이다. 두 방식은 동일한 Bounding Box를 서로 다른 좌표 체계로 표현한 것이다.

IoU(Intersection over Union)는 두 Bounding Box가 얼마나 겹치는지를 나타내는 지표이다. 두 박스의 교집합 넓이를 합집합 넓이로 나눈 값이며, 0이면 전혀 겹치지 않고, 1이면 완전히 일치한다.

IoU는 주로 모델의 예측 박스와 정답(Ground Truth) 박스가 얼마나 일치하는지 평가할 때 사용한다. 객체 탐지 성능을 평가할 때는 IoU가 설정한 기준(예: 0.5) 이상이면 올바르게 탐지한 것으로 판정한다. NMS(Non-Maximum Suppression)에서는 예측 박스끼리의 IoU가 기준값보다 높으면 같은 객체를 가리키는 중복 박스로 판단하여 제거한다. 이외에도 IoU를 기반으로 한 Loss를 사용해 Bounding Box의 위치와 크기를 학습하기도 한다.

IoU는 두 박스가 겹치지 않으면 서로 얼마나 떨어져 있는지와 관계없이 항상 0이 된다는 한계가 있다. 따라서 두 박스가 겹치지 않는 경우에는 IoU만으로 예측 박스가 정답 박스에 얼마나 가까운지 구분하기 어렵다. 이를 보완하기 위해 겹치는 정도뿐 아니라 박스 간의 위치 관계를 반영하는 GIoU(Generalized IoU), DIoU(Distance IoU) 등의 변형이 등장했다.

## Confidence Score
Confidence Score는 모델이 예측한 결과에 부여하는 점수로, 보통 0~1 사이의 값을 가진다. 값이 높을수록 모델이 해당 예측을 더 확신한다는 의미이다. 다만 점수가 의미하는 것은 모델마다 다르다. 객체가 존재할 가능성이나 특정 클래스에 속할 확률을 나타내기도 하며, 일부 모델에서는 예측 박스의 위치 정확도까지 반영한다.

## Precision, Recall, mAP
Object Detection에서 예측 박스는 정답 박스와의 IoU가 기준(예: 0.5) 이상이고 클래스가 일치하면 TP(True Positive)로 판정한다. 조건을 만족하지 못한 예측이나 같은 객체를 중복으로 탐지한 결과는 FP(False Positive)이고, 실제 정답 중 탐지하지 못한 것은 FN(False Negative)이다.

Precision은 모델이 탐지한 결과 중 실제 정답인 비율(TP / (TP + FP))이고, Recall은 실제 정답 객체 중 모델이 찾아낸 비율(TP / (TP + FN))이다. Confidence Threshold를 높이면 점수가 낮은 예측이 제외되면서 일반적으로 Precision은 높아지고 Recall은 낮아진다. 반대로 Threshold를 낮추면 더 많은 객체를 탐지해 Recall은 높아지지만, 잘못된 예측도 늘어나 Precision은 낮아질 수 있다.

AP(Average Precision)는 Precision과 Recall의 관계를 나타내는 Precision-Recall 곡선의 아래 면적이다. Confidence Threshold를 바꿔가며 여러 지점의 Precision과 Recall을 계산해 구하며, 값이 클수록 두 지표를 모두 잘 유지한다는 뜻이다. mAP(mean Average Precision)는 클래스별 AP를 평균한 값으로, Object Detection의 성능을 평가할 때 사용한다.

## NMS
YOLO, Faster R-CNN 같은 객체 탐지 모델은 이미지 전체에 후보 박스를 촘촘하게 깔고 예측하기 때문에, 하나의 객체에 대해 여러 개의 박스가 나올 수 있다. 이를 그대로 두면 같은 객체를 여러 번 탐지한 것이 되어 평가 과정에서 FP가 늘어난다.

NMS(Non-Maximum Suppression)는 추론 과정에서 중복된 박스를 제거하는 후처리 방법이다. 먼저 Confidence Threshold보다 낮은 박스를 제외하고, 남은 박스를 Confidence Score가 높은 순서로 정렬한다. 이후 가장 높은 점수의 박스를 선택하고, 해당 박스와의 IoU가 설정한 기준값 이상인 박스를 제거한다. 남은 박스가 없을 때까지 이 과정을 반복한다.

다만 서로 다른 객체가 가까이 있거나 겹쳐 있으면 정상적인 탐지 결과까지 제거될 수 있다. IoU 기준값에 따라서도 결과가 달라지는데, 기준값을 낮추면 서로 다른 객체의 박스까지 제거될 수 있고, 높이면 중복 박스가 남을 수 있다.

반면 DETR은 Object Query를 사용하고, 학습 과정에서 정답과 예측을 1:1로 매칭하기 때문에 중복 예측이 줄어든다. 따라서 별도의 NMS 없이도 동작한다.