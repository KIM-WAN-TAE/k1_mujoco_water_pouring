# 최종 실행의 내부 제어 모듈

공개 실행 명령은 루트의 `run.sh`입니다. 이 폴더는 시뮬레이터, 관측/좌우 정규화, teacher 제어, 접촉·뚜껑·물 모델과 최종 정책을 연결하는 공통 구현입니다.

기존 모듈 이름은 상호 import 관계를 유지하기 위해 남겼습니다. 독립적인 과거 실험 main은 제거했으며, 현재 호출 관계에서 쓰이지 않는 최상위 함수·클래스 264개를 제외했습니다. 최종 PPO와 DAPG 업데이트, 모델, reward, 수집·검증·GUI 진입점은 각각 `policy/`, `data/generation/`, `validation/`, `simulation/`에 있습니다.

`vision_seat_rotation.Control`은 현재 사용되는 `base`와 `pose` 모드만 지원합니다. 이전 실험의 `sensor`·`profile` 분기는 필요한 모델과 생성 코드가 이 인수인계본에 없어 제거했습니다. 지원하지 않는 모드는 생성 시 `ValueError`로 안내합니다.
