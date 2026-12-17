# k1_mujoco_water_pouring

K1 robot water-pouring simulation in MuJoCo with PPO and DAPG reinforcement learning.

## GitHub 소스 배포 안내

Git 저장소에는 코드·설정·시뮬레이션 자산·보정값·문서와 데이터 메타데이터를 포함합니다. 대용량 실행 패키지(`environment/site-packages/`, `environment/lib/`), 96개 원본 시범(`data/water_pouring_96/episodes/`)과 학습용 복사본(`artifacts/audit/fix/half_cup/data/`), 실행 결과(`outputs/`)는 Git에서 제외합니다. 원본 파일과 패키지의 다운로드 배포는 아직 설정되지 않았습니다.

아래 실행 안내는 이 파일들을 모두 갖춘 **전체 인수인계 폴더** 기준입니다. GitHub 체크아웃만으로 전체 검증·학습·시범 재생을 실행할 수는 없습니다. 실행하려면 전체 인수인계본에서 제외된 폴더를 같은 상대경로로 복원해야 합니다. `MANIFEST.sha256`도 전체 인수인계본을 검사하는 목록입니다.

## 전체 인수인계 폴더 안내

**이 폴더 전체를 복사해 전달하면 됩니다.** 기존 `/home/robotis-ai/k1` 및 제작자의 가상환경을 참조하지 않습니다. 코드·MuJoCo 장면/로봇/물체 자산·96개 raw 데이터·보정값·정책 체크포인트·Python 패키지와 필요한 네이티브 라이브러리를 포함합니다.

실행 기준: **Ubuntu 24.04 / Linux x86_64 / Python 3.12**, 설치된 NVIDIA 그래픽 드라이버(`nvidia-smi` 사용 가능). 화면을 여는 PC에는 데스크톱 디스플레이가 필요합니다. Python 표준 라이브러리와 Linux/그래픽 드라이버는 OS에서 제공하며, 포함된 실행 라이브러리는 `environment/`에 있습니다. `setup.sh`는 기존 PC의 환경을 변경하지 않고 준비 상태를 검사합니다.

## 처음 실행

폴더 이름이나 위치를 바꿔도 아래 명령은 같습니다.

```bash
cd K1_water_RL_handoff
./setup.sh --full
./open_mujoco.sh
```

MuJoCo 창에서 로봇·테이블·물병·컵을 확인합니다. 마우스로 시점을 조절할 수 있습니다. 시범 재생은 다음과 같습니다. SPACE로 재생/일시정지하며, 창을 닫으면 종료합니다.

```bash
./open_mujoco.sh --play
./open_mujoco.sh --episode right_2000 --play
```

화면 없는 서버에서는 PNG로 환경을 확인할 수 있습니다.

```bash
./run.sh view --headless --output outputs/scene.png
```

## 실제 작업 명령

```bash
# 96개 raw 무결성 검사 / 양손 대표 시범을 처음부터 재실행
./run.sh check --hash
./run.sh replay left_0004 right_2000

# 새 teacher 시도 수집: 기본은 최종 채택된 96개 배치·seed·cut 설정을 재실행
# --limit 2는 첫 mirrored pair; 최종 채택은 reset replay와 75–85mL 성공 조건 적용
./run.sh collect --workers 1 --limit 2

# BC 초기화 → 같은 조건의 PPO·DAPG 학습 → 개발 집합 선택 → 독립 평가
./run.sh train --workers 4

# 명시한 후보 모델의 독립 평가. --limit은 실행 확인용 부분집합
./run.sh evaluate --algorithm ppo --checkpoint outputs/current/ppo_00.pt --workers 1 --limit 2

# 최종 시범 label / 오른손 각도 보정 생성 단계
./run.sh generate --help

# 실제 최종 MLP와 demo label로 PPO/DAPG 수치 업데이트 확인 (CPU, 성능평가 아님)
./run.sh python -m validation.updates
```

`--output`을 생략하면 새 결과는 이 폴더의 `outputs/` 아래에 생성합니다. 기존 결과를 덮어쓰지 않습니다. `replay all`은 96개 전체를 재생 검증합니다. 수집 중 생성되는 각 raw는 관절 명령·센서·헤드 RGB·촉각을 포함합니다. 수집은 기존 최종 배치 설정을 재현하며, 새 위치 분포 탐색 실행을 뜻하지 않습니다.

## 코드 위치

| 폴더 | 실제 역할 |
|---|---|
| `simulation/viewer.py` | MuJoCo 환경 열기, 시범 재생, PNG 렌더링 |
| `simulation/assets/` | 실제 로봇·IKEA 장면·병·뚜껑·컵·물 렌더링 자산 |
| `simulation/core/` | 실제 실행에서 공유하는 환경/IK/보간 기반 코드 |
| `policy/common/model.py` | 최종 288차원 입력 MLP, actor/critic/BC head |
| `policy/common/rewards.py` | 공통 reward 및 제어 간격을 반영하는 GAE |
| `policy/ppo/train.py` | 최종 PPO 업데이트 |
| `policy/dapg/{train,natural_gradient}.py` | 최종 DAPG/NPG 업데이트·Fisher/CG/KL 제한 |
| `policy/pipeline.py` | BC·rollout·학습·모델 선택·독립 평가 순서 |
| `data/generation/` | 실제 teacher 수집, replay 채택, 최종 label·각도 보정 생성 |
| `validation/` | 무결성, 리플레이, 정책 평가, 업데이트·독립 폴더 검사 |
| `runtime/k1/` | 위 실행이 호출하는 공통 제어·관측·접촉·물 모델 모듈 |

중간 실험 실행부, 사용하지 않는 optimizer·수집 함수, 이전 asset 제작/리뷰 도구 및 원래 작업 폴더를 읽는 비교 스크립트는 제외했습니다. 실제 실행이 재사용하는 공통 함수는 유지했으며 제거 내역은 `docs/runtime_trim.json`에 있습니다. 추가 Python 의존성은 `environment/`이므로 별도의 제작자 가상환경이 필요하지 않습니다. 출고 폴더에는 심볼릭 링크를 남기지 않았으며 필요한 파일을 모두 포함합니다.

## 데이터와 모델 상태

`data/water_pouring_96/`는 좌 48 + 우 48, 48개 mirrored pair의 실제 raw 복사본입니다. 각 episode는 처음부터의 명령 replay 성공, 75–85mL 조건으로 채택한 MuJoCo teacher 시범입니다. 실제 사람이 원격 조작한 시범으로 표시하지 않습니다. 원시 `phase`는 궤적 인덱스이며 의미 단계 instruction label과 다릅니다. 이 공유본에는 별도의 프레임별 의미 단계 annotation이 없습니다.

`outputs/current/`와 `outputs/baseline/`은 포장 시점의 후보·비교 기준 결과 **스냅샷**입니다. 인수인계 폴더가 원래 실행 중인 학습 결과를 실시간으로 따라가지 않습니다. 현재 시스템은 시각 기반 기본 제어, 관절·촉각 이력과 보정기, residual MLP를 함께 사용합니다. 정책 성공률은 체크포인트의 전체 평가 결과로 확인하며, 부분 실행 확인을 전체 성능평가로 해석하지 않습니다.

`artifacts/`에는 현재 실행이 실제 읽는 checkpoint·teacher trajectory·보정값·시범 label·평가 계획과 비교 기준 결과를 보존했습니다. 읽기 전용 입력으로 취급하고 새 결과는 `outputs/`에 생성합니다. 과거 대용량 runs 전체나 중복 데이터 ZIP은 포함하지 않았습니다.

## 자원·검증·보고서

기본 학습 worker 4, 수집/평가 1이며 Torch/BLAS CPU 스레드는 1입니다. 기존 CPU/GPU 온도·사용률·메모리 감시를 유지합니다. 각 실행의 `resources.jsonl`에서 대기 여부를 확인할 수 있습니다. 기본 검증은 새 학습을 시작하지 않습니다.

- `outputs/handoff_check.json`: 외부 링크·외부 Python 패키지 차단 및 모델/최종 입력 로딩 검사
- `outputs/update_check.json`: 실제 288차원 MLP의 PPO/DAPG 업데이트 검사
- `docs/validation_evidence/collection.json`: 새로 수집하고 replay 검증한 양손 2개
- `docs/handoff_validation.json`: 폴더 위치 변경 후 검사와 최종 검증 기록
- `MANIFEST.sha256`: 인수인계 파일 SHA-256 목록
- `docs/technical_report/`: 최종 PPT/PDF와 설명 이미지
- `docs/position_report/`: 96개 배치와 도달 범위 근사 시각화

```bash
sha256sum -c MANIFEST.sha256
```

이 검사는 전체 파일을 읽습니다. 원본 출처 기록에 남은 과거 절대경로는 이력 정보이며 실행 의존 경로가 아닙니다.
