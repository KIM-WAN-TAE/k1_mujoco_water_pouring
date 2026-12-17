K1 물 따르기 데이터 공유본

96개 에피소드, 왼손 48개와 오른손 48개, 좌우 대칭 배치 48쌍입니다.
fix/half_cup/manifest.json의 현재 96개를 고정한 스냅샷입니다.
원본 complete=false는 54쌍 목표에 대한 상태입니다. 이 공유본은 48쌍입니다.
MuJoCo 교사 제어기로 생성한 시범이며 목표 물의 양은 80 mL, 채택 범위는 75~85 mL입니다.

폴더 구성
  episodes/left/<id>/raw.npz       왼손으로 물병을 잡는 원본 기록
  episodes/right/<id>/raw.npz      오른손으로 물병을 잡는 원본 기록
  각 폴더의 metadata.json         원본 에피소드 메타데이터
  각 폴더의 attempts.json         원본 성공 및 재생 검증 기록
  각 폴더의 diagnostics.json      원본 진단과 뚜껑 안착 측정
  manifest.json                   상대 경로와 원본 SHA-256을 포함한 전체 목록
  index.csv                       96개 목록과 물의 양, 손, 배치쌍, 프레임 수
  joints.json                     38개 관절 순서와 좌우 변환
  schema.json                     각 NPZ 필드의 실제 shape와 dtype
  validation.json                 이번 복사 및 배열 검사 결과
  provenance/                     원본 목록, 수집 코드 일부, 출처 매핑
  tools/load_demo.py              좌표 변환을 지원하는 NumPy 로더
  tools/verify_dataset.py         공유본 무결성과 데이터 읽기 검사
  tools/check_replay.py           외부 K1 MuJoCo 프로젝트가 필요한 기존 재생 도구
  splits/train.json              원본 학습용 96개 ID

raw.npz 배열
  joint_target       float64 (T,38), 100 Hz, 목표 관절각(rad)
  sensor             float32 (K,508), 25 Hz
  head_rgb           uint8 (K,180,320,3), 25 Hz RGB 이미지
  tactile_n          float64 (K,2,4,3,3), 접촉 힘(N)
  phase              int64 (T,), 제어기가 참조한 궤적 진행 인덱스
  observation_tick   int64 (K,), 센서를 측정한 제어 틱
K는 ceil(T/4)입니다. observation_tick은 0,4,8,...입니다.
센서는 해당 틱의 명령을 적용하기 전 값입니다. 시간(s)은 틱/100으로 계산합니다.
sensor의 앞 38개는 관절각(rad), 다음 38개는 각속도(rad/s)입니다.
나머지 432개는 16x9 RGB 평균 축소 이미지를 펼친 값/255입니다.
head_rgb에는 압축 영상으로 다시 변환하지 않은 원본 배열을 보존했습니다.
NPZ는 무손실 압축 컨테이너이며 np.load(...,allow_pickle=False)로 읽습니다.
phase는 물 잡기 등의 5단계 정수 라벨이 아닙니다. 별도의 단계 경계를 만들지 않았습니다.
기존 seat, closed, release_step 이벤트는 metadata.json에 원래 단위 그대로 있습니다.
release_step은 2 kHz 물리 서브스텝, seat/closed는 100 Hz 제어 틱입니다.

좌표와 좌우 변환
joint_target, sensor의 관절 값과 head_rgb는 역할 기준으로 좌우를 정규화한 데이터입니다.
오른손 에피소드 head_rgb는 원래 물리 카메라를 좌우 반전한 영상입니다.
tactile_n은 물리적 왼손, 오른손 순서이며 네이티브 패드 좌표를 보존합니다.
tools/load_demo.py의 load(id)는 역할 기준으로 촉각도 맞춥니다.
load(id,physical=True)는 관절 및 이미지도 물리적 좌우 좌표로 돌려줍니다.
관절 순서와 permutation/sign은 joints.json을 따릅니다.

사용 예
  python3 -m pip install numpy
  python3 tools/verify_dataset.py
  python3 tools/load_demo.py left_0004

Python 예제
  import numpy as np
  with np.load('episodes/left/left_0004/raw.npz', allow_pickle=False) as z:
      rgb = z['head_rgb']
      tick = z['observation_tick']
      target_at_frame = z['joint_target'][tick]
      print(rgb.shape, target_at_frame.shape)

검증과 분할
모든 원본의 verified/success가 True인지, 물의 양, 이벤트 순서, 안착 거리 조건을 확인했습니다.
파일 복사 전후 SHA-256 일치, 96개 고유 ID, 48쌍, 배열 형식과 유한값을 검사했습니다.
이 정리 작업에서 물리 시뮬레이션을 새로 96회 재실행하지 않았습니다.
기존 재생 검증 근거는 attempts.json과 diagnostics.json에 보존했습니다.
모든 에피소드는 원본에서 train으로 지정됐습니다. 검증 분할을 새로 만들지 않았습니다.
분할이 필요하면 같은 pair의 왼손과 오른손 에피소드를 같은 분할에 넣으세요.
물의 양과 접촉 진단은 시뮬레이션 값입니다.

이 폴더는 NumPy 데이터 읽기를 위해 독립적으로 공유할 수 있습니다.
MuJoCo 재생에는 별도의 K1 모델, 자산, 코드와 해당 환경이 필요합니다.
provenance/code는 수집 방식 확인을 위한 일부 코드이며 전체 시뮬레이터가 아닙니다.
외부 업로드나 제3자 전송은 수행하지 않았습니다.
