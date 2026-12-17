# Transformer 기반 Object Detection

## CNN과 Vision Transformer
CNN은 작은 필터(Kernel)로 이미지의 가까운 영역부터 특징을 추출하고(locality), 같은 필터를 이미지 전체에 적용한다(weight sharing). 덕분에 물체의 위치가 달라도 비슷한 패턴을 찾을 수 있고, 적은 데이터로도 잘 학습한다. 다만 멀리 떨어진 영역 간의 관계를 보려면 여러 층을 거쳐야 한다.

ViT는 이미지를 작은 Patch로 잘라 토큰(Token)으로 만들고, Self-Attention으로 모든 Patch 간의 관계를 학습한다. 그래서 초기 단계부터 이미지 전체의 관계를 파악할 수 있다. 하지만 CNN처럼 가까운 영역부터 살펴보는 구조적 규칙이 적어서, 어떤 영역이 중요하고 서로 어떤 관계가 있는지 학습하려면 많은 데이터가 필요하다. 또 Patch가 늘어날수록 계산량이 제곱으로 커진다.

정리하면, CNN은 이미지의 지역적인 특징을 먼저 학습하도록 구조에 규칙을 넣어둔 모델이고, ViT는 상대적으로 적은 규칙을 바탕으로 데이터에서 Patch 간의 관계를 학습하는 모델이다. 물체 검출에서는 CNN으로 특징을 추출하고, Transformer로 이미지 전체의 관계를 파악하는 방식으로 둘을 함께 쓸 수 있다.

## Transformer의 기본 구조
Transformer는 토큰의 나열(시퀀스)을 입력받아 다른 시퀀스를 출력하는 구조로, Encoder와 Decoder로 이루어져 있다. 문장의 단어든 이미지의 Patch든 모두 토큰으로 다룰 수 있다. Encoder는 입력 토큰들 사이의 관계를 파악해 각 토큰에 주변 문맥이 반영되도록 한다. Decoder는 Encoder의 출력을 참고해 최종 출력을 만들어낸다.

## Attention

## DETR

## Object Query

## Hungarian Matching