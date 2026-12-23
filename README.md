# ScarletVineAssistant

실버 팰리스의 스칼렛 바인 매치에서 손패를 분석하고 제출·교체·상점 선택을 추천하는 비공식 Windows 프로젝트입니다. LLM이나 외부 API 없이 로컬에서 실행합니다.

## 현재 단계

[개발 계획](docs/ROADMAP.md)의 1~4단계 핵심 모듈(로컬 OpenCV 인식 · 규칙 엔진 · 비복원 교체/상점 추천 · 읽기 전용 PySide6 오버레이 · 안전 중단 장치 포함 입력 검증 및 SQLite 기록)을 구현했고, [Hideout Guides 데이터](docs/HIDEOUT_DATA.md) 기반으로 검증을 마쳤습니다.

남은 작업:
- 카드 휘장(`헌정`, `잠복` 등) · 에디션의 OpenCV 시각 자동 인식 (현재 인장 적용 카드 상태 추적 + 혼돈 카드 시각 인식 지원)
- Windows 단독 실행 배포본 패키징

## 구성

- `src/scarlet_vine/data/` — Hideout Guides 게임 데이터(`scarlet_gambit.json`)와 타입 안전 로더
- `src/scarlet_vine/rules/` — 1~5장 조합(8장 218 / 9장 381 / 10장 637), 족보 판정, 순서 추적 점수 엔진(헌정 중첩·앙코르 재발동 가정 분리)
- `src/scarlet_vine/capture/` — Windows 클라이언트 영역 읽기 전용 캡처
- `src/scarlet_vine/vision/` — 화면 상태 분류(`hand/seal_target/shop/settlement/finale_choice/transition/run_end/lobby/stage_select/tutorial_popup/animating`), 숫자·문양·혼돈 카드 분리 인식(8~10장 겹침·선택 확대 보정), HUD 숫자 인식, 보유 정보원(`HAND`/`SHOP`)·보유 인장·상점·스테이지 선택 인식, 연속 프레임 안정화
- `src/scarlet_vine/advisor/` — 전수 제출 추천, 비복원 교체 시뮬레이션(고정 시드), 상점 이자·시너지·리롤·5/5 정보원 교체 판단, 밀랍 인장 타겟팅 플래너
- `src/scarlet_vine/overlay/` — 클릭 통과 읽기 전용 PySide6 오버레이 및 보조 모니터용 `--companion` 대시보드
- `src/scarlet_vine/input/`, `automation/`, `storage/` — 옵트인 표준 Windows 입력 검증(포커스·가림·선택 불일치·제출 전 프리뷰 교차검증·`ESC` 중단), 풀 루프 실행(`--auto-next` 다중 라운드·인장 사용·정보원 교체·전술적 드로우 제출 포함), 로컬 SQLite 예측 오차 기록
- `scripts/` — 데이터/에셋 동기화, 캡처, 손패 분석, 오버레이, 실행 CLI
- `tests/` — 데이터 무결성, 규칙 엔진, 다해상도 합성 인식, 안전 중단 장치 테스트
- `docs/` — [개발 계획](docs/ROADMAP.md), [Hideout 데이터 정리](docs/HIDEOUT_DATA.md)

## 빠른 시작 (Windows, Python 3.11+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\sync_hideout_data.py --download-assets
.\.venv\Scripts\python.exe -m pytest
```

### 실행 예시

```powershell
# 읽기 전용 PySide6 오버레이 (기본 권장; 보조 모니터 대시보드는 --companion)
.\.venv\Scripts\python.exe scripts\run_overlay.py
.\.venv\Scripts\python.exe scripts\run_overlay.py --companion

# 자동 진행 드라이런 (읽기 전용, 클릭 없음)
.\.venv\Scripts\python.exe scripts\run_auto.py

# 옵트인 자동 입력 실행 (ESC로 즉시 중단, 게임과 동일 권한 필요)
.\.venv\Scripts\python.exe scripts\run_auto.py --allow-input
.\.venv\Scripts\python.exe scripts\run_auto.py --allow-input --auto-next --max-runs 5
```

게임 화면과 플레이 기록(`captures/`, `assets/`, `*.db`)은 로컬에 보관합니다. 기여할 때는 계정 식별자가 담긴 원본 화면 대신 합성 데이터를 사용하세요.
