# Persistent World Models

신경망 게임 world model은 **플레이어가 바꾼 세계를, 시야 밖에 나갔다 돌아왔을 때도 기억하는가?**

Crafter(와 Procgen miner)에서 블록을 놓거나 흙을 판 뒤 N프레임 떠났다가 돌아오는 재방문 시나리오를 만들고, 생성 모델을 네 번 바꿔 같은 평가로 측정함.

<img src="assets/demo.gif" width="760">

돌을 놓고 왼쪽으로 8칸 갔다가 같은 길로 돌아오는 같은 키 입력. 시작 16프레임만 실제 Crafter이고, 이후는 각 모델의 출력만으로 진행 (Phase 1 모델, 차이가 드러나는 seed를 고른 예시)

## 결론

- **어떤 생성 모델도 memory 없이는 잊음**: UNet, diffusion, RSSM, MaskGIT 모두 블록이 몇 프레임만 시야 밖에 있어도 거의 0. context를 16프레임으로 늘려도 같음
- **칸별 memory가 기억을 만듦**: 지나온 칸마다 가장 최근 모습을 저장해 다음 시야에 맞춰 넣으면, 결정론 모델(UNet, MaskGIT)은 64프레임 뒤에도 0.87~0.97 기억
- **남은 실패는 대부분 위치 추적**: 위치를 정답으로 주면 UNet·diffusion·MaskGIT 모두 0.94 이상. 위치는 라벨 없이 "모델이 그린 화면이 한 칸 밀렸나"로 추적함
  - 예외: diffusion은 그럴듯한 다른 세계를 상상해 위치가 더 자주 어긋나고 (N=64 0.70), RSSM은 상상 중 오류가 memory에 써져 굳음 (정답 위치를 줘도 0.52)
- **행동 라벨도, 실제 프레임 여러 장도 필요 없었음**: 라벨 없이 배운 latent action, 이미지 한 장 시작, 처음 보는 게임(miner)에서도 같은 수준

## 결과 요약

Crafter 돌·table 설치 960개 (N = 1~64). 다시 보인 순간 블록을 기억한 비율

| 모델 | Phase | 재생 (전체 / N=64) | 실제 위치 기준 |
|---|---|---|---|
| UNet (memory 없음) | 1 | 0.11 / 0.00 | 0.10 |
| UNet + memory | 1·2 | **0.96 / 0.87** | **0.90** |
| Diffusion + memory | 2 | 0.88 / 0.70 | 0.77 |
| RSSM (memory 없음) | 3 | 0.03 / 0.00 | 0.02 |
| RSSM + memory | 3 | 0.41 / 0.18 | 0.36 |
| 토큰 + latent action (memory 없음) | 4 | 0.14 / 0.01 | 0.18 |
| 토큰 + latent action + memory | 4 | **0.95 / 0.87** | **0.92** |
| 위와 같음, 이미지 한 장으로 시작 | 4 | 0.95 / 0.87 | 0.92 |

- **재생**: 기록된 행동을 그대로 넣어 같은 길로 복귀. **실제 위치 기준**: 실제 Crafter로 길을 찾아 복귀하고, 모델 화면의 같은 칸을 채점
- Procgen miner (Phase 4, 학습형 토크나이저, 위치 라벨 없음): 흙 파기 1.00 / N=64 0.97, 이미지 한 장 0.99 / 0.97, memory 없음 0.83 / 0.52

## Phase

| Phase | 바꾼 것 | 알게 된 것 |
|---|---|---|
| [1](report/phase1_README.md) | 망각 측정 + 위치 기반 memory (UNet) | 짧은 context는 4프레임 만에 0%. memory를 붙이면 같은 길 복귀 N=64에서 0.85. 실패는 대부분 위치 오류 |
| [2](report/phase2_README.md) | 목적함수를 diffusion으로 | 망각은 흐림이 아니라 정보의 문제. 다른 길 복귀의 약점은 낡은 프레임 검색 → 칸별 최신 합성으로 해결. diffusion은 실제 세계와 더 빨리 갈라짐 (0.90 → 0.77) |
| [3](report/phase3_README.md) | Dreamer RSSM | 고정 크기 상태는 관측을 받아도 화면 밖 변화를 담지 못함 (0.02). memory를 붙이면 관측 중엔 0.93이지만, 상상 중 오류가 memory에 써져 굳음 (0.41) |
| [4](report/phase4_README.md) | Genie식 토큰 + latent action + MaskGIT, 이미지 한 장, 새 게임 | 라벨 없이 배운 행동, 이미지 한 장, 처음 보는 게임 모두 기억함. 실패 원인은 매번 위치 추적 쪽 (LAM 선택, 위치 판정 규칙) |

## 한계

- 모델마다 학습 seed 1개
- 칸 단위로 스크롤되는 2D 게임(Crafter, miner)만 다룸. 부드러운 스크롤과 3D는 하지 않음
- 재생 평가는 같은 길로 돌아오고, 학습 데이터에도 같은 길로 돌아오는 정책이 포함됨 (맵 seed는 겹치지 않음)
- 평가 단순화를 위해 Crafter를 낮으로 고정 (원본보다 좀비가 적음)

## 코드

- `src/`: 환경·데이터 수집, 모델 (`src/models/`: UNet, diffusion, RSSM, 토큰 dynamics, LAM, VQ-VAE, memory), 학습, 평가 (`eval_revisit`, `eval_closed_loop`, `eval_real_return`, `eval_observe`, `eval_miner`)
- `configs/`: 실험 설정 (결과 이름 = config 이름)
- `scripts/`: Phase별 실행 체인 (`run_*.sh`), 진단·그림
- 환경: `environment.yml` (conda `pcwm`). Procgen 데이터 수집만 별도 env (`src/collect_procgen.py` 참고)
