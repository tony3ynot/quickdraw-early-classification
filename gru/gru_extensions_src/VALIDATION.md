# 제작 시 검증 기록

- 수식·통계·정책 선택·캐시 정합성·보고서·워크플로 검사: 58개 중 46개 통과.
- PyTorch가 필요한 12개 검사는 현재 환경에 PyTorch가 없어 명시적으로 건너뛰었습니다. 실제 학습·추론·역전파 성공을 의미하지 않습니다.
- 전체 Python 파일 문법 검사 및 사용자 VM과 같은 Python 3.10 문법 검사 통과.
- ECEC의 정확한 임계값 탐색과 무작위 전수 탐색 비교, off-diagonal 융합, 중복 prefix 재사용, 검증 집합 분할 비중복·재현성 확인.
- Ranking Loss는 독립 NumPy 계산으로 수식을 확인했습니다. 과거 target detach·lambda=0 gradient 대조·실제 cache/online 추론 검사는 VM에서 실행됩니다.
- 생성된 비교 그림·표 검사는 합성 fixture이며 실제 QuickDraw 새 알고리즘 결과가 아닙니다. 합성 결과는 패키지에 실험 결과로 포함하지 않았습니다.
- `scripts/smoke_ecec.sh` 또는 `scripts/smoke_ranking.sh`를 기존 GPU VM에서 통과한 뒤 정식 실행합니다.
- 기존 baseline 데이터·가중치·결과는 읽기만 하며 새 실험에 별도 출력 폴더를 사용합니다.
