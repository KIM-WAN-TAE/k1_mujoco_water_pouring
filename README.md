<div align="center">

# K1 · MuJoCo Water Pouring

**K1 로봇의 양손 물 따르기 시뮬레이션**<br>
시범 데이터 수집부터 PPO · DAPG 학습, 재생 검증까지

![MuJoCo](https://img.shields.io/badge/Simulation-MuJoCo-006D77?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square)
![PPO · DAPG](https://img.shields.io/badge/RL-PPO%20%C2%B7%20DAPG-725AC1?style=flat-square)
![Demonstrations](https://img.shields.io/badge/Demonstrations-96-F2A541?style=flat-square)

[시뮬레이션](#시뮬레이션) · [실행하기](#실행하기) · [학습과 검증](#학습과-검증) · [프로젝트 구조](#프로젝트-구조)

</div>

![K1 로봇이 MuJoCo 환경에서 물병을 기울여 컵에 물을 따르는 장면](docs/media/simulation_overview.png)

<div align="center">
<sub>실제 MuJoCo 시범 명령을 재생해 렌더링한 장면입니다.</sub>
</div>

## 시뮬레이션

물병과 뚜껑을 양손으로 조작하고, 컵에 물을 따른 뒤 병을 다시 닫는 작업을 다룹니다. 시각·관절·촉각 관측을 사용하는 기본 제어와 residual MLP를 연결하고, 같은 조건에서 PPO와 DAPG를 학습·비교합니다.

[![MuJoCo 물 따르기 시범 영상 — 클릭하면 MP4 열기](docs/media/water_pouring_demo.gif)](docs/media/water_pouring_demo.mp4)

**[▶ MP4 영상 보기](docs/media/water_pouring_demo.mp4)** · 실제 시간 배속 · 무음<br>
위 미리보기는 `left_0004` teacher 시범의 재생입니다. 학습된 정책의 독립 평가 성공률을 나타내지 않습니다. 렌더링 출처와 재생 결과는 [시각자료 기록](docs/media/provenance.json)에 보존합니다.

| 시뮬레이션 | 시범 데이터 | 학습 파이프라인 |
| :--- | :--- | :--- |
| K1 로봇 · 양손 조작 | 좌 48 + 우 48 에피소드 | BC → PPO / DAPG |
| 물병 · 뚜껑 · 종이컵 | 좌우 대칭 배치 48쌍 | 288차원 입력 MLP |
| 목표 80 mL | 채택 범위 75–85 mL | 개발 집합 선택 → 독립 평가 |

## 실행하기

> **GitHub 소스본과 전체 실행본은 포함 파일이 다릅니다.**<br>
> 이 저장소에는 코드·장면 자산·보정값·체크포인트·데이터 메타데이터가 들어 있습니다. 실행 패키지, 원본 시범과 실행 결과는 별도이며, 다운로드 배포는 아직 설정되지 않았습니다. 아래 명령은 해당 파일을 복원한 **전체 인수인계 폴더**에서 실행합니다.

실행 환경: **Ubuntu 24.04 · Linux x86_64 · Python 3.12 · NVIDIA 그래픽 드라이버**. 창을 열려면 데스크톱 디스플레이가 필요합니다.

```bash
# 프로젝트 루트에서 실행
./setup.sh --full
./open_mujoco.sh --play
```

**SPACE** 재생·일시정지 · **마우스** 시점 조절 · **ESC** 창 닫기

```bash
# 오른손 시범 재생
./open_mujoco.sh --episode right_2000 --play

# 화면 없는 서버에서 장면 저장
./run.sh view --headless --output outputs/scene.png
```

<details>
<summary><strong>전체 실행본에 필요한 별도 파일</strong></summary>

전체 인수인계본에서 다음 폴더를 같은 상대경로로 복원합니다. GitHub 체크아웃만으로 전체 시범 재생·데이터 검증·학습을 실행할 수는 없습니다.

| 경로 | 내용 |
| :--- | :--- |
| `environment/site-packages/` | 포함된 Python 실행 패키지 |
| `environment/lib/` | 필요한 네이티브 라이브러리 |
| `data/water_pouring_96/episodes/` | 96개 원본 시범과 에피소드별 기록 |
| `artifacts/audit/fix/half_cup/data/` | 학습에서 읽는 원본 시범 복사본 |

`outputs/`도 Git에서 제외합니다. 기존 `outputs/current/`·`outputs/baseline/` 스냅샷을 사용하는 명령에는 전체 인수인계본의 해당 결과가 필요합니다. 새 결과는 `outputs/` 아래에 생성합니다.

</details>

## 학습과 검증

```bash
# 원본 96개 SHA-256 검사와 양손 대표 시범 재생
./run.sh check --hash
./run.sh replay left_0004 right_2000

# 새 teacher 시도 수집 및 재생 검증: 첫 좌우 대칭 배치
./run.sh collect --workers 1 --limit 2

# BC 초기화 → PPO / DAPG 학습 → 개발 집합 선택 → 독립 평가
./run.sh train --workers 4

# 포함된 PPO 체크포인트의 부분 실행 확인
./run.sh evaluate --algorithm ppo \
  --checkpoint artifacts/audit/fix/half_angle/ppo_00.pt \
  --workers 1 --limit 2

# 실제 시범 label을 이용한 PPO / DAPG 수치 업데이트 검사
./run.sh python -m validation.updates --warm
```

`--limit`을 지정한 평가는 실행 확인용 부분집합입니다. 전체 정책 성능은 독립 평가 전체 결과로 판단합니다. 수집은 기존 채택 배치 설정의 재현이며, 시범은 사람이 원격 조작한 데이터가 아닌 **MuJoCo teacher 시범**입니다.

## 프로젝트 구조

| 경로 | 역할 |
| :--- | :--- |
| [`simulation/`](simulation/) | MuJoCo 장면·로봇·물체 자산, 환경·IK, 뷰어 |
| [`policy/common/`](policy/common/) | 288차원 MLP, reward, GAE |
| [`policy/ppo/`](policy/ppo/) | PPO 업데이트 |
| [`policy/dapg/`](policy/dapg/) | DAPG, Fisher/CG, KL 제한 |
| [`policy/pipeline.py`](policy/pipeline.py) | BC·rollout·학습·모델 선택·평가 순서 |
| [`data/generation/`](data/generation/) | teacher 수집, replay 채택, label·각도 보정 생성 |
| [`data/`](data/) | 데이터 명세·목록·좌우 변환·로더 |
| [`runtime/k1/`](runtime/k1/) | 관측·접촉·물 모델과 내부 제어 모듈 |
| [`validation/`](validation/) | 데이터·리플레이·평가·업데이트·실행본 검사 |

## 문서와 재현 기록

- [전체 인수인계·실행 안내](docs/HANDOFF.md)
- [데이터 명세와 로더](data/)
- [기술 보고서와 설명 자료](docs/technical_report/)
- [배치·도달 범위 시각화](docs/position_report/)
- [인수인계 검증 기록](docs/handoff_validation.json)
- [로봇·장면·물체 자산 출처](docs/asset_sources.json)

`MANIFEST.sha256`은 별도 실행 패키지와 원본 데이터를 포함한 **전체 인수인계본**의 무결성 목록입니다. 전체 파일을 복원한 뒤 `sha256sum -c MANIFEST.sha256`으로 확인합니다. 각 자산의 라이선스와 출처는 해당 폴더의 문서를 따릅니다.
