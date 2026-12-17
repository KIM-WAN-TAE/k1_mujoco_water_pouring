# 기존 PET 에셋을 사용한 접촉 기반 개봉·따르기

[아이시스 ECO 300mL 판매 페이지](https://www.11st.co.kr/products/8002680259?inpu=&trCtgrNo=895019&trTypeCd=22)를 형태의 기준으로 삼았습니다. 시뮬레이션 외형은 [Mint의 CC0 Plastic Water Bottle](https://mint.gg/free-3d-models/plastic-water-bottle) 공개 GLB를 사용합니다. 원본 메시는 한 덩어리여서 뚜껑 경계에서 삼각형을 자르고 축과 크기를 조정했습니다. 병 몸체 폭은 약 58 mm, 분리된 뚜껑 높이는 11 mm입니다. 원본 텍스처 대신 MuJoCo의 투명 PET와 분홍색 재질을 적용했습니다. 아이시스 상품 치수를 실측한 파일은 아닙니다.

- [원본 GLB](assets/mint_plastic_water_bottle.glb) · [병 몸체 OBJ](assets/pet_body.obj) · [분리된 뚜껑 OBJ](assets/pet_cap.obj)
- 각 물체의 충돌체를 분리했습니다. [DexAgent MIT 구현](https://github.com/dexagent1/DexAgent/blob/e29bdad8ed3e95b2c9ee2eea9044a6b4115ec633/tool_library/skills/construct_bottle.py)처럼 뚜껑 회전과 축방향 이동을 나사 피치로 결합합니다. 실제 뚜껑 조인트가 설정 회전량과 이동량에 도달하면 병 쪽 나사 결합이 풀립니다.
- K1은 골반을 고정하고 관절 서보로만 움직입니다. 로봇 손과 병·뚜껑 사이에는 용접이나 위치 고정 제약이 없습니다. 왼손 엄지와 다른 손가락의 병 접촉 및 10 mm 이상 실측 리프트를 확인합니다. 왼손과 오른손의 유효 접촉이 있을 때만 뚜껑 회전 명령을 진행합니다. 뚜껑이 풀려도 오른손 접촉이 끊기면 실패로 처리합니다.
- 물의 흐름은 별도 [점성 자유표면 유체 해석](../fluid/README.md)에서 계산합니다. 현재 K1 접촉 시험은 물 입자 없이 실행하며, 조건을 충족한 시도의 병 자세만 `--vof-pose`로 내보냅니다. 아래 지그의 입자 시험은 초기 실험 기록입니다.

## 실행

프로젝트 루트에서 실행합니다. 영상에는 EGL과 ffmpeg가 필요합니다.

```bash
PY=../../k1/ikea_hands/.venv/bin/python
"$PY" -m physical.convert_asset
"$PY" -m physical.verify_asset --output /tmp/asset_bench.json
MUJOCO_GL=egl "$PY" -m physical.trial --debug --video /tmp/contact_trial.mp4 --report /tmp/contact_trial.json
```

`physical.verify_asset`는 고정 지그에서 뚜껑을 당기고 회전시킨 후, 컵 위에서 병을 기울이는 부품 시험입니다. 로봇 시연의 성공 여부는 `physical.trial`에서 별도로 확인합니다. 시연 시험의 종료 코드 1은 실패 또는 파지 중단을 뜻합니다. 기존 `run.py collect` 출력과 가중치는 파지 보조 모델에서 얻은 결과이며 이 실험에는 사용하지 않습니다.

## 현재 검증 결과

- [에셋 시험](../runs/contact_pet/asset_bench.json)에서 뚜껑을 위로 당겼을 때 나사 결합이 유지됐고, 회전 토크를 가하면 뚜껑이 분리됐습니다. 지그로 기울인 병에서 48개 입자 중 39개가 컵에 들어갔습니다.
- [K1 시험](../runs/contact_pet/k1_contact_trial.json)에서는 왼손이 실제 접촉으로 병을 최대 약 3 cm 들어 올렸습니다. 이후 양손 파지를 유지하지 못해 뚜껑 회전 명령을 생략하고 종료했습니다. [시험 영상](../runs/contact_pet/k1_contact_trial.mp4)
