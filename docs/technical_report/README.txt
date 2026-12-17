K1 물 따르기 데이터 생성 및 PPO/DAPG 기술 보고

최종 발표자료는 같은 이름의 PPTX와 PDF입니다. PDF는 PPTX를 LibreOffice Impress 24.2로 직접 변환했습니다.
제공된 기술보고 PDF와 대응되는 원본 PPTX의 파란색 헤더·카드·페이지 구성을 적용했습니다.
본문은 Noto Sans, 한글은 Noto Sans CJK KR을 사용하며 PDF에 서체를 임베딩했습니다.
40장, LaTeX 기반 수식 24개를 포함합니다.
수정본은 수식 크기를 줄이고, 24개 수식 각각에 기호의 의미와 설계 의도를 설명했습니다. equation_explanations.json에 설명 원문이 있습니다. 수식은 고해상도 무손실 그림으로 삽입했고 LaTeX 원문은 equations.tex와 각 슬라이드의 발표자 노트에 보존했습니다.
수식 그림은 PowerPoint 네이티브 수식 개체가 아닙니다. 문구·표·카드 본문은 편집할 수 있습니다.
이미지 설명 7장을 추가했습니다. 공유본 right_2502를 새 MuJoCo에서 명령 재생해 외부 장면을 캡처했고 최종 물 양과 성공 결과가 원본과 일치했습니다.
원본 NPZ RGB, 명령 재생 외부 캡처, 저장 작업자 텔레메트리의 재렌더링을 구분해 표시했습니다. 데스크톱 전체 화면은 공유본에 포함하지 않았습니다.
visual_sources.json에 이미지별 출처·tick·시간이 있으며, evidence/visual_replay.json에 새 재생 결과가 있습니다.

근거 시각은 2026-12-16 17:22 KST입니다. 이후 학습이 진행돼도 이 자료의 중간 수치가 자동 변경되지는 않습니다.
완료된 개발 평가와 진행 중인 240회 독립 평가를 구분했습니다. 독립 평가의 최종 승패는 확정하지 않았습니다.
현재 실제 구현은 기존 시각 기반 정책 위의 6축 정렬 residual입니다. 전체 관절 단일 MLP를 처음부터 다시 학습한 실험으로 설명하지 않았습니다.
이번 작업은 보고서 작성이며 학습 중인 프로세스나 가중치를 변경하지 않았습니다.

파일 안내
  *.pptx / *.pdf              최종 발표자료 및 변환본
  equations.tex / .json       수식 원문과 슬라이드 대응
  slide_sources.csv          슬라이드별 근거 파일
  snapshot.json              진행 중 실험의 고정 시각·완료 건수
  evidence/                  실제 코드·설정·통계의 사본과 해시
  assets/                    그림 및 수식 이미지
  review/                    PDF 렌더링 확인용 미리보기
  verification.json          구조·페이지·수식·오버플로 검사 결과

원 논문
  PPO — Schulman et al. (2017), https://arxiv.org/abs/1707.06347
  DAPG — Rajeswaran et al. (2018), https://arxiv.org/abs/1709.10087
본문 수식은 원 논문 일반식과 로컬 구현의 계수를 구분해 작성했습니다.
