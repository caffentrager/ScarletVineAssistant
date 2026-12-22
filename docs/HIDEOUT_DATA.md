# Hideout Guides 데이터 정리 (`scarlet_gambit.json`)

- **출처**: `https://www.hideoutgacha.com/games/silver-palace/mini-games`
- **데이터 버전**: `1.0.0.17`
- **로컬 저장 위치**: `src/scarlet_vine/data/scarlet_gambit.json`
- **갱신 스크립트**: `scripts/sync_hideout_data.py`

## 1. `ROADMAP.md` 용어 ↔ Hideout Guides 데이터 매핑

| `ROADMAP.md` (한국어) | Hideout Guides (영어) | 데이터 키 | 비고 |
| --- | --- | --- | --- |
| 스칼렛 바인 매치 | Scarlet Gambit | `gambit` | 52장 표준 덱 (문양 4종 × 랭크 13종) |
| 문양 | Suits | `suits` | `Rose`, `Feather`, `Snowflake`, `Moon` |
| 족보 / 족보 레벨 | Hands / Hand level | `hands`, `lagers` | 9개 족보 + 족보별 라거(Lager) 9종 |
| 칩 / 배수 | Chips / Integrity | `chips`, `mult`, `gChips`, `gMult` | 최종 점수 = `Chips × Integrity` |
| 정보원 | Confidants | `confidants` | 총 72종 (이름/효과 기재 59종, 미기재 13종) |
| 휘장(카드 강화) | Insignias | `insignias` | 총 8종 (`Seize`, `Bellow`, `Morph`, `Sacrifice`, `Lurk`, `Bind`, `Opportune Moment`, `Chaos`) |
| 헌정 | Sacrifice Insignia | `insignias[3]` | `×2 Integrity`, 제출 시 파괴 확률 25% (`GlassCardBreakChance=25`) |
| 앙코르 | Encore | `confidants` (`id=34`) | 페이스 카드(`J, Q, K`) 득점 시 1회 추가 발동 |
| 밀랍 인장(소모품) | Wax Seals | `seals` | 총 18종 (기재 16종, 미기재 2종) |
| 에디션(카드/정보원 특수 효과) | Editions | `editions` | 5종 (`Fear`, `Cunning`, `Delight`, `Fervour`, `Fate`) |
| 상점 / 재화 | Table Service / Insider Info | `packs`, `rules_n` | 초기 5, 리롤 기본 4(+1 누적), 남은 제출 횟수 보상 1 |
| 대전 상대 / 홀 | Players / Halls | `players`, `halls` | 캐릭터 6명, 총 23개 홀, 라운드별 목표 점수 포함 |

## 2. 기본 규칙 상수 (`rules_n`)

- `InitialHands`: 4 (라운드당 기본 제출 횟수)
- `InitialDiscards`: 4 (라운드당 기본 교체 횟수)
- `HandLimit`: 8 (기본 손패 상한)
- `MaxJokerSlots`: 5 (기본 정보원 슬롯)
- `MaxConsumableSlots`: 2 (라거/밀랍 인장 슬롯)
- `InitialMoney`: 5 (시작 Insider Info)
- `ShopRefreshCost`: 4 / `ShopRefreshCostAdd`: 1 (상점 리롤 기본 4, 리롤마다 +1)
- `LeftHandsReward`: 1 (남은 제출 횟수당 보상)
- `GlassCardBreakChance`: 25 (헌정 카드 파괴 확률 25%)

## 3. 족보별 기본값 및 레벨당 증가량 (`hands`)

| `type` | 족보 | 기본 카드 수 | 기본 Chips | 기본 Integrity | 레벨당 Chips | 레벨당 Integrity | 대응 Lager |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | Straight Flush | 5 | 100 | 10 | +40 | +5 | Ambrosia Lager |
| 5 | Four of a Kind | 4 | 80 | 8 | +40 | +4 | Quadra Lager |
| 6 | Full House | 5 | 60 | 6 | +25 | +3 | Smokey Lager |
| 7 | Flush | 5 | 50 | 6 | +15 | +3 | Unity Lager |
| 8 | Straight | 5 | 40 | 4 | +30 | +3 | Five Moons Lager |
| 9 | Three of a Kind | 3 | 40 | 3 | +20 | +2 | Triple Brew Lager |
| 10 | Two Pair | 4 | 40 | 2 | +20 | +2 | Double Strength Lager |
| 11 | One Pair | 2 | 30 | 2 | +15 | +2 | Golden Lager |
| 12 | High Card | 1 | 10 | 1 | +10 | +2 | Solo Lager |

## 4. 원본 데이터 내 미확정(`X`) 및 미기재 항목

원본 페이지(`1.0.0.17`)에서 수치가 `X`로 남아 있거나 텍스트가 비어 있는 항목은 임의 추정하지 않고 명시적으로 분리했습니다. 규칙 엔진의 `ScoringAssumptions.placeholder_overrides`로 실게임 확인값을 주입할 수 있습니다.

### `X` 플레이스홀더 항목
- **Confidant #16 (`Wax Collector`)**: `gains ×X Integrity for every 3 Wax Seals used.`
- **Confidant #26 (`Odd Supremacy`)**: `Odd-ranked cards (A, 9, 7, 5, and 3) played trigger X extra times during scoring.`
- **Confidant #27 (`Even Supremacy`)**: `Even-ranked cards (10, 8, 6, 4, and 2) played trigger X extra times during scoring.`
- **Confidant #35 (`Coronation`)**: `K and Q cards played grant ×X Integrity during scoring.`
- **Confidant #41 (`Fortune Crown`)**: `Has a X% chance to increase the levels of cards played.`
- **Confidant #46 (`Wonder Crown`)**: `Odd-ranked cards (A, 9, 7, 5, and 3) grant +X Chips during scoring.`
- **Wax Seal #4 (`Data Leak`)**: `Double your Insider Info to a maximum of X.`
- **Insignia (`Opportune Moment`)**: `Grants a X% chance to gain +20 Integrity. Grants a X% chance to gain 20 Insider Info.`

### 이름·효과 텍스트 미기재 항목
- **Confidants #60 ~ #72** (13종): 구매/판매 가격, 등급, 등장 확률, 이미지 슬러그(`conf-uniqueranks.webp` 등)는 존재하나 이름과 효과 설명이 비어 있음.
- **Wax Seals #17 ~ #18** (2종): 가격(`buy=3, sell=1`)만 존재하고 이름과 효과 설명이 비어 있음.

## 5. 화면 인식용 공식 이미지 에셋

`scarlet_gambit.json`에는 52장 카드(`deck`), 4종 문양(`suits`), 7종 휘장(`insignias`), 72종 정보원(`confidants`)의 상대 이미지 경로(`/images/silver-palace/minigames/*.webp`)가 포함되어 있습니다. 1단계 OpenCV 템플릿 매칭이 필요할 때 아래 명령으로 로컬(`assets/hideout/`, gitignore 대상)에 내려받을 수 있습니다.

```powershell
.venv\Scripts\python.exe scripts\sync_hideout_data.py --download-assets
```
