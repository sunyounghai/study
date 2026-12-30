# Transformer 기반 Object Detection

## CNN과 Vision Transformer
CNN은 작은 필터(Kernel)로 이미지의 가까운 영역부터 특징을 추출하고(locality), 같은 필터를 이미지 전체에 적용한다(weight sharing). 덕분에 물체의 위치가 달라도 비슷한 패턴을 찾을 수 있고, 적은 데이터로도 잘 학습한다. 다만 멀리 떨어진 영역 간의 관계를 보려면 여러 층을 거쳐야 한다.

ViT는 이미지를 작은 Patch로 잘라 토큰(Token)으로 만들고, Self-Attention으로 모든 Patch 간의 관계를 학습한다. 그래서 초기 단계부터 이미지 전체의 관계를 파악할 수 있다. 하지만 CNN처럼 가까운 영역부터 살펴보는 구조적 규칙이 적어서, 어떤 영역이 중요하고 서로 어떤 관계가 있는지 학습하려면 많은 데이터가 필요하다. 또 Patch가 늘어날수록 계산량이 제곱으로 커진다.

정리하면, CNN은 이미지의 지역적인 특징을 먼저 학습하도록 구조에 규칙을 넣어둔 모델이고, ViT는 상대적으로 적은 규칙을 바탕으로 데이터에서 Patch 간의 관계를 학습하는 모델이다. 물체 검출에서는 CNN으로 특징을 추출하고, Transformer로 이미지 전체의 관계를 파악하는 방식으로 둘을 함께 쓸 수 있다.

## Transformer의 기본 구조
Transformer는 토큰의 나열(시퀀스)을 입력받아 다른 시퀀스를 출력하는 구조로, Encoder와 Decoder로 이루어져 있다. 문장의 단어든 이미지의 Patch든 모두 토큰으로 다룰 수 있다. Encoder는 입력 토큰들 사이의 관계를 파악해 각 토큰에 주변 문맥이 반영되도록 한다. Decoder는 Encoder의 출력을 참고해 최종 출력을 만들어낸다.

## Attention
Attention은 각 토큰이 다른 토큰을 얼마나 참고할지 가중치로 계산하고, 그 가중치를 이용해 다른 토큰의 정보를 반영하는 방식이다. 이 과정을 통해 각 토큰에 주변 문맥이 반영된 새로운 표현을 만든다. CNN이 가까운 영역부터 살펴보는 구조라면, Attention은 입력에 따라 어떤 토큰을 더 중요하게 볼지 계산한다는 차이가 있다.

Attention에서는 각 토큰으로부터 Query, Key, Value 세 가지를 만든다. Query는 해당 토큰이 찾고 있는 정보, Key는 각 토큰이 가진 정보를 나타내는 이름표, Value는 실제로 전달되는 내용이다.

도서관에서 책을 찾는 상황에 비유하면, Query는 내가 찾고 싶은 주제, Key는 책을 구분하는 제목이나 키워드, Value는 책에 담긴 실제 내용이라고 볼 수 있다. 찾고 싶은 주제(Query)와 책의 키워드(Key)를 비교해 관련성이 높은 책을 찾고, 해당 책의 내용(Value)을 더 많이 참고하는 방식이다.

세 가지는 같은 입력 토큰에 서로 다른 학습 가능한 가중치를 곱해 만든다. 한 토큰의 Query를 다른 모든 토큰의 Key와 비교해 유사도를 계산하고, 그 결과를 바탕으로 각 토큰의 Value를 얼마나 반영할지 결정한다.

## DETR
DETR(DEtection TRansformer)은 CNN과 Transformer를 결합한 물체 검출 모델이다. 기존 검출 모델은 여러 후보 박스를 만들고, 겹치는 박스를 NMS(Non-Maximum Suppression)로 걸러내는 과정이 필요했다. DETR은 Object Query를 이용해 물체의 위치와 클래스를 직접 예측하며, 별도의 NMS 과정 없이 결과를 출력한다.

먼저 CNN으로 이미지의 특징 맵을 추출하고, 이를 토큰 형태로 만들어 위치 정보와 함께 Transformer Encoder에 입력한다. Decoder에서는 Object Query가 Encoder의 출력을 참고해 각 객체에 대한 정보를 만들고, FFN을 통해 클래스와 박스 좌표를 예측한다.

학습할 때는 예측 결과와 실제 정답을 Hungarian Matching으로 일대일 매칭해 Loss를 계산한다. 이렇게 각 예측이 서로 다른 정답을 담당하도록 학습하기 때문에 중복 예측을 줄일 수 있고, NMS도 필요하지 않다.

## Object Query
Object Query는 DETR의 Decoder에 입력되는 학습 가능한 벡터 N개로, 각각 이미지 속 물체를 찾는 역할을 한다. 이미지에서 직접 추출하는 값이 아니라 모델이 학습하는 파라미터이다.

Decoder에서는 Object Query가 Cross-Attention을 통해 Encoder 출력에서 필요한 정보를 가져온다. Query끼리는 Self-Attention으로 서로 정보를 주고받으며, 이를 통해 각 Query가 서로 다른 물체를 예측하는 데 도움을 준다. 이후 각 Query의 결과는 FFN(Feed Forward Network, 순방향 신경망)을 거쳐 클래스와 박스 좌표로 변환된다.

Query의 개수 N은 한 번에 예측할 수 있는 최대 객체 수를 의미한다. 이미지에 있는 물체가 N개보다 적으면 남는 Query는 실제 물체가 없다는 의미의 No Object로 분류된다.

## Hungarian Matching