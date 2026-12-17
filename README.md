# moeviz

Mixture-of-Experts 모델이 토큰마다 어떤 expert를 거치는지 보는 로컬 도구입니다.
프롬프트를 넣으면 expert 선택이 노드 격자에 실시간으로 그려지고, 실행은 저장되어 다시 재생할 수 있으며,
끝난 뒤에는 그 프롬프트에서 expert별로 얼마나 쓰였는지 볼 수 있습니다.

일부 expert만 RAM에 올리는 방법을 연구하기 전에, 실제 routing이 어떻게 생겼는지 관찰하려고 만들었습니다.

## 실행

Apple Silicon 맥과 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
uv run moeviz
```

브라우저에 뷰어가 열립니다. 처음 실행하면 모델(약 4GB)을 내려받습니다.

| 옵션 | 뜻 |
|---|---|
| `--model <id>` | 불러올 mlx-lm 모델. 기본값 `mlx-community/OLMoE-1B-7B-0125-Instruct-4bit` |
| `--no-model` | 모델 없이 시작. 저장된 실행만 봅니다 |
| `--traces <dir>` | 실행을 저장할 폴더. 기본값 `./traces` |
| `--port <n>` | 기본값 8765 |
| `--no-browser` | 브라우저를 자동으로 열지 않음 |

## 화면 읽는 법

- 격자의 세로는 층, 가로는 expert입니다. 노드가 크고 진할수록 자주 쓰인 expert이고, 빈 고리는 한 번도 안 쓰인 expert입니다.
- 주황색은 지금 지나는 토큰이 고른 expert입니다. 위에서 아래로 층을 따라 내려갑니다.
- 재생 위치를 끝으로 옮기면 주황색이 사라지고 그 프롬프트의 최종 사용량만 남습니다. 저장된 실행은 이 상태로 열립니다.
- 노드에 마우스를 올리면 정확한 횟수가 나옵니다. 아래 표에는 많이 쓰인 순서로 전부 있습니다.
- 생성 중에는 최신 토큰을 따라갑니다. 속도를 고르거나 위치를 옮기면 그때부터 직접 조작합니다.
- 키보드: 스페이스는 재생/일시정지, ←/→는 토큰 이동.

## 저장되는 것

실행 하나가 `traces/` 아래 파일 두 개입니다.

- `<id>.json`: 뷰어가 읽는 파일. `meta`, `tokens`, 그리고 토큰 × 층별로 고른 expert(`topk`)와 가중치(`weights`).
- `<id>.npz`: 64개 expert 전체의 router 점수. `scores` 배열, 모양은 `[토큰, 층, expert]`, float16.

```python
import json, numpy as np
run = json.load(open("traces/<id>.json"))
scores = np.load("traces/<id>.npz")["scores"]   # 선택되지 않은 expert의 점수까지 포함
```

프롬프트 토큰도 포함됩니다. 모델은 프롬프트를 한 번에 처리하지만, 재생할 때는 토큰 하나씩 보여 줍니다.

## 알아둘 점

- 지원하는 모델은 mlx-lm에서 층마다 `mlp.gate`, `mlp.num_experts`, `mlp.top_k`를 가진 구조입니다. 실행해서 확인한 것은 OLMoE뿐입니다.
- 4bit 양자화 모델의 routing은 원본 정밀도와 조금 다를 수 있습니다.
- 가중치 크기는 불러온 모델에서 expert 하나가 차지하는 바이트로 계산합니다(OLMoE 4bit는 약 3.5MB).

## 테스트

```bash
uv run pytest                  # 빠른 테스트
uv run pytest -m model         # 실제 OLMoE로 확인: 기록한 top-8이 모델이 실제로 실행한 expert와 같은지
node --test tests/core.test.mjs
```
