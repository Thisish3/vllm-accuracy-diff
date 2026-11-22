# vllm-accuracy-diff

vLLM의 어텐션 백엔드(FlashAttention, FlashInfer, Triton, FlexAttention)와 KV 캐시 자료형(auto, fp8)을 바꿔 가며, 같은 입력에 대한 출력 확률을 Hugging Face Transformers(eager, fp32) 기준값과 비교합니다. 백엔드끼리도 서로 비교해서, 혼자 크게 어긋나는 조합을 표시합니다.

목표는 "오류 없이 돌지만 출력이 조용히 틀리는" 조합을 찾는 것입니다. 예: vLLM #67772(ALiBi 모델이 FlashInfer + FP8 KV에서 ALiBi를 잃음)는 이 방식으로 잡혀야 하는 알려진 버그라서, 양성 대조군으로 씁니다.

## 무엇을 비교하나

| 경로 | 방법 |
|---|---|
| prefill | 고정 텍스트 4개(산문, 코드, 숫자, 긴 글)의 토큰별 log p를 `prompt_logprobs`로 받아 기준과 비교 |
| decode | 짧은 프롬프트 3개에서 greedy로 48토큰 생성, 그 토큰들의 log p를 기준 모델이 같은 토큰에 준 값과 비교. 기준 모델의 1순위와 같은 비율도 기록 |

표시(flag) 규칙: 최악 지표(긴 글 포함 prefill의 NLL 차이, decode 평균 |Δlog p|)가 `--abs-tol`(기본 0.1)보다 크고, 같은 KV 자료형의 다른 백엔드 중앙값의 `--peer-factor`(기본 3)배보다 클 때. 값은 첫 실행 결과를 보고 조정합니다.

## 실행 (데스크탑, RTX 3060 Ti, WSL2)

```bash
cd ~/vllm-accuracy-diff
uv venv --python 3.12 && source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e ~/vllm --torch-backend=auto   # vLLM main
uv pip install transformers accelerate

# 1) 양성 대조군부터: bloom-560m에서 FlashInfer + fp8만 표시되어야 함
python -m accdiff.sweep --out results/$(date +%F)-control --models bigscience/bloom-560m

# 2) 전체
python -m accdiff.sweep --out results/$(date +%F)
```

- 설정 하나는 별도 프로세스로 돌고, 결과는 `results/.../<모델>/<설정>.json`(+ `.log`)에 남습니다. 중간에 끊겨도 다시 실행하면 이어서 합니다.
- 결과 표: `results/.../summary.md`
- 지원하지 않는 조합은 `error` 칸에 이유가 남습니다. 이것도 결과입니다(예: 경고 없이 다른 백엔드로 바뀌는지, 명확한 오류인지).

## 표시가 뜨면

1. 같은 설정으로 `--eager`를 켜고 다시 돌려 CUDA graph·compile 문제인지 나눕니다.
2. vLLM 이슈와 PR에서 같은 증상이 이미 있는지 찾습니다.
3. 최소 재현 스크립트(#67772처럼 10줄 안팎)를 만들고, 원인 코드를 찾은 뒤 이슈/PR로 올립니다.
