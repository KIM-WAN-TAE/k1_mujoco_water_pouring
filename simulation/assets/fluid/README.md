# PET 물병 따르기 유체 해석

[OpenFOAM interFoam](https://api.openfoam.com/2412/interFoam_8C.html)으로 물과 공기의 3차원 비압축성 흐름을 계산합니다. 각 격자에 물의 체적분율 `alpha.water`를 저장하는 VOF 방식입니다. 영상에는 `alpha.water = 0.5` 경계면을 무색 투명하게 그립니다. 물의 양은 셀 부피에 체적분율을 곱해 집계합니다.

| 해석 조건 | 설정값 |
|---|---|
| 물의 밀도 | 998.2 kg/m³ |
| 물의 동점성계수 | 약 1.004 × 10⁻⁶ m²/s |
| 물의 점성계수 | 0.001002 Pa·s |
| 물–공기 표면장력 | 0.07274 N/m |
| 접촉각 | PET 85°, 종이컵 65° |
| 격자 간격 | 약 4 mm |

물의 물성은 20°C 기준값입니다. 접촉각은 실물 표면을 측정하기 전의 가정입니다. 계산에는 병 속 공기, 열린 목, 컵 벽, 바닥과 외곽 받침을 포함합니다. 박스 상부는 대기에 열려 있습니다. PET 장면과 목 높이·입구 직경을 맞춘 격자 벽을 사용하고, 영상에는 기존 PET 메시를 표시합니다. [IAPWS 점성 기준](https://iapws.org/technical-guidance/release/viscosity) · [IAPWS 표면장력 기준](https://iapws.org/technical-guidance/release/Surf-H2O)

## 실행

```bash
# OpenFOAM v1912를 Ubuntu Noble 패키지에서 프로젝트 안에 준비합니다.
bash fluid/setup_ubuntu.sh

python3 -m fluid.foam_case --output runs/new_water_vof --openfoam-root .runtime/foamroot --ranks 10
python3 -m fluid.post runs/new_water_vof --output runs/new_water_vof/result.json

# 영상은 별도 Python 환경에서 렌더링합니다.
python3 -m venv .runtime/vof-venv
.runtime/vof-venv/bin/pip install numpy scikit-image vtk pillow
.runtime/vof-venv/bin/python -m fluid.render runs/new_water_vof --output runs/new_water_vof/pour.mp4
```

K1에서 실제 접촉으로 뚜껑을 분리하고 병 입구를 컵 위로 가져간 시도만 `physical.trial --vof-pose …`에서 CFD 입력 자세를 저장합니다. 저장한 자세는 `fluid.foam_case --pose …`에 전달할 수 있습니다. CFD는 열린 병의 특정 기울기에서 시작하는 오프라인 해석입니다. 물의 힘을 MuJoCo 관절 제어에 되먹임하거나 움직이는 병의 전체 궤적을 해석하는 결합은 적용되지 않았습니다. 현재 검증 영상에는 로봇 동작을 합성하지 않았습니다.

## 검증 결과

약 4 mm 격자 181,564개에서 물 120.0 mL로 시작해 1.20초까지 계산했습니다. 컵에 97.28 mL가 들어갔고 계산 영역 물 부피의 최대 변화율은 0.00067%였습니다. [무색 투명 따르기 영상](../runs/water_vof_pour/clear_water_pour.mp4) · [시점별 부피와 설정](../runs/water_vof_pour/result.json) · [K1 개봉 시험 결과](../runs/water_vof_pour/dry_robot_vof_gate.json)
