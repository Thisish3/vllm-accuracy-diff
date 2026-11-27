<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo-light.svg" alt="vllm-accuracy-diff" width="64">
  </picture>
</p>

<h1 align="center">vllm-accuracy-diff</h1>

<p align="center">
  <b>vLLM의 백엔드와 서빙 기능을 바꿔 가며, 출력이 맞는지와 얼마나 빨라지는지를 직접 재 본 기록.</b><br>
  정확도는 Hugging Face Transformers 기준값과 비교하고, 성능은 기능을 하나씩 바꿔 반복 측정한 뒤 신뢰 구간으로 판단합니다.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License"></a>
  <img src="https://img.shields.io/badge/vLLM-main%20f9d1824a7-30a2ff" alt="vLLM main">
  <img src="https://img.shields.io/badge/GPU-RTX%203060%20Ti%20(SM86)-555" alt="RTX 3060 Ti">
  <a href="https://github.com/vllm-project/vllm/pull/70241"><img src="https://img.shields.io/badge/found-vLLM%20%2370241-8250df" alt="vLLM PR 70241"></a>
  <a href="https://github.com/huggingface/transformers/pull/51359"><img src="https://img.shields.io/badge/found-Transformers%20%2351359-8250df" alt="Transformers PR 51359"></a>
</p>

<p align="center">
  <a href="#빠른-시작"><b>빠른 시작</b></a> ·
  <a href="#1-정확도-비교"><b>정확도</b></a> ·
  <a href="#이-하니스로-찾은-버그"><b>찾은 버그</b></a> ·
  <a href="#2-서빙-기능별-성능"><b>성능</b></a> ·
  <a href="#추측-디코딩"><b>추측 디코딩</b></a>
</p>

> [!NOTE]
> GPU 한 장(RTX 3060 Ti 8GB, WSL2)과 1.5B 이하 모델로 잰 결과입니다. 큰 모델이나 여러 GPU에서는 숫자가 달라질 수 있고, 그 부분은 재 보지 않았습니다.

## 빠른 시작

```bash
uv venv --python 3.12 && source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install -e ~/vllm --torch-backend=auto   # vLLM main 소스
uv pip install transformers accelerate datasets

# FlashInfer는 처음 실행할 때 커널을 컴파일합니다. torch와 같은 CUDA 13 nvcc를 쓰게 합니다.
export CUDA_HOME=$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13 PATH=$CUDA_HOME/bin:$PATH

python -m accdiff.sweep --out results/acc --models bigscience/bloom-560m   # 정확도: 양성 대조군 하나
python -m featbench.run --out results/feat && python -m featbench.analyze results/feat   # 성능
```

## 담은 것

| 폴더 | 하는 일 |
|---|---|
| [`accdiff/`](accdiff) | 설정마다 vLLM을 따로 띄워 토큰 log 확률을 받고(`run_vllm.py`), Transformers 기준값과 다른 설정들의 중앙값에 비교해 표시(`sweep.py`) |
| [`featbench/`](featbench) | 서버를 설정별로 띄워 `vllm bench serve`를 반복(`run.py`, `run2.py`), Welch 구간으로 비교(`analyze.py`), 토큰 도착 시각에서 엔진 스텝 복원(`timeline.py`), 그래프(`charts.py`) |
| [`docs/results/`](docs/results) | 정확도·성능 전체 결과표 |

측정 환경: RTX 3060 Ti 8GB(SM86), WSL2 Ubuntu 22.04, vLLM main `f9d1824a7`(2026-11-26), torch 2.14.0+cu132.

## 1. 정확도 비교

### 무엇을 비교하나

| 경로 | 방법 |
|---|---|
| prefill | 고정 텍스트 4개(산문, 코드, 숫자, 긴 글)의 토큰별 log p를 `prompt_logprobs`로 받아 기준과 비교 |
| decode | 짧은 프롬프트 3개에서 greedy로 48토큰 생성, 그 토큰들의 log p를 기준 모델이 같은 토큰에 준 값과 비교. 기준 모델의 1순위와 같은 비율도 기록 |

표시(flag) 규칙: 가장 나쁜 지표가 0.1보다 크고, 같은 모델의 다른 설정들 중앙값의 3배(또는 가장 좋은 설정의 10배)보다 클 때입니다. 기준 하나만 믿지 않고 다른 백엔드와도 비교하는 이유는 아래 Falcon 사례에 있습니다.

### 결과 (모델 6개 × 백엔드 5개 × KV 2종 = 60개 조합)

| 모델 | 결과 |
|---|---|
| opt-125m, SmolLM2-360M, Qwen2.5-0.5B, Qwen3-0.6B | 지원되는 조합은 모두 기준과 거의 같음(prefill NLL 차이 0.003 이하). fp8 KV에서는 오차가 커지지만 양자화로 예상되는 수준. Qwen2.5는 fp8에서 decode 1순위 일치가 93.8 %로 가장 많이 흔들림 |
| bloom-560m (ALiBi) | **FlashInfer 조합 3개 표시**(NLL +5.1~5.4). 알려진 vLLM [#67772](https://github.com/vllm-project/vllm/issues/67772)(FlashInfer가 ALiBi를 무시)이 SM86에서도 재현됨. fp8을 켜면 vLLM이 FlashInfer를 자동으로 골라 경고 없이 틀린 출력을 냄 |
| falcon-rw-1b (ALiBi) | 수상한 결과 두 가지에서 **새 버그 2개**를 찾음(아래) |

지원하지 않는 조합(예: SM86의 FlashAttention + fp8, Triton + fp8, FlexAttention + ALiBi)은 모두 명확한 오류로 시작을 거부했습니다. 조용히 다른 길로 가지 않았다는 뜻이라 이것도 정상 결과입니다. 전체 표: [`docs/results/accdiff-2026-11-27.md`](docs/results/accdiff-2026-11-27.md)

### 이 하니스로 찾은 버그

| 어디 | 증상 | 원인 | 올린 것 |
|---|---|---|---|
| vLLM | Falcon에서 `--kv-cache-dtype fp8`이 무시됨. fp8을 켜도 KV 캐시 토큰 수(9,216)와 출력이 그대로 | `falcon.py`가 RoPE·ALiBi 어텐션 층을 만들 때 `cache_config`를 넘기지 않아, 층이 KV 자료형을 `auto`로 잡음 | 이슈 [#70240](https://github.com/vllm-project/vllm/issues/70240), PR [#70241](https://github.com/vllm-project/vllm/pull/70241) |
| Transformers | Falcon의 eager 어텐션이 긴 문장에서 틀림. 모든 vLLM 백엔드가 기준과 −1.1 어긋나 보였던 원인 | 4.45(#31421)부터 ALiBi 편향을 마스크에 미리 합치는데, eager 경로가 한 번 더 더해 기울기가 2배가 됨 | PR [#51359](https://github.com/huggingface/transformers/pull/51359) |

두 번째는 **기준값 자체가 틀린** 경우였습니다. vLLM 백엔드들끼리는 서로 같고 기준만 달랐던 점, 그리고 같은 Transformers의 sdpa 구현이 vLLM과 일치했던 점이 단서였습니다.

## 2. 서빙 기능별 성능

### 방법

- 모델 Qwen2.5-1.5B-Instruct, `vllm serve` + `vllm bench serve`
- 기준(baseline)에서 기능 하나만 바꾼 설정 5개, 그리고 baseline과 똑같은 설정을 서버만 다시 띄워 돌린 대조군(`baseline_b`)
- 부하 2종: 랜덤(입력 512, 출력 128), 공통 앞부분(1024)이 반복되는 요청
- 동시 사용자 1, 8, 32명 × 5회 반복. 차이는 Welch 95 % 구간이 0을 포함하지 않을 때만 "효과"로 봅니다.

![기능별 효과](docs/images/feat_effects_c32.png)

### 결과 (동시 32명)

| 바꾼 것 | 결과 |
|---|---|
| CUDA graph 끔 | 토큰 간격 8.7 → 30.5 ms, 처리량 −46~54 %. 1.5B는 작아서 커널을 띄우는 CPU 시간이 계산보다 큼 |
| prefix caching 끔 | 공통 앞부분 부하에서 처리량 −59 %, 첫 토큰 시간 +91 %. 랜덤 부하의 중앙값은 차이 없음 |
| chunked prefill 끔 | 랜덤 부하에서 토큰 간격 p99가 187 → 158 ms로 **좋아짐**(예상과 반대) |
| chunk 512 | 토큰 간격 p99 −68 %, 첫 토큰 시간 p50 −56 %. 대신 처리량 −4.7 %, 첫 토큰 시간 p99 +8 % |
| 서버만 재실행 | 처리량 중앙값은 ±0.5 % 안에서 재현. p99 지표는 재실행만으로 ±10 % 흔들려서, p99 차이 15 % 미만은 효과로 보지 않음 |

### 왜 그렇게 나왔나

클라이언트가 받은 토큰 시각을 모으면 엔진 스텝의 끝 시각이 보입니다(실행 중인 모든 요청이 스텝마다 토큰을 하나씩 받기 때문). 이것으로 스텝 시간을 복원했습니다([`featbench/timeline.py`](featbench/timeline.py)).

![스텝 시간](docs/images/step_timeline_c32.png)

- 디코드만 하는 스텝은 약 11.5 ms, 512토큰 프롬프트를 함께 처리하는 스텝은 프롬프트 하나당 약 50~60 ms입니다. **토큰 간격 p99는 가장 긴 혼합 스텝의 길이**입니다.
- 예산(`max_num_batched_tokens`)은 baseline과 chunked prefill 끔 모두 2,048입니다. chunked prefill을 끄면 디코드 토큰이 예산 일부를 차지해 512토큰 프롬프트가 한 스텝에 3개까지만 들어갑니다. 켜면 남은 예산을 4번째 프롬프트의 일부로 채워 스텝이 더 길어집니다(최대 187 ms vs 166 ms).
- chunk 512에서 첫 토큰 시간 중앙값이 크게 좋아진 데에는 **측정 방식의 효과**가 섞여 있습니다. 동시 사용자 수가 고정된 부하에서는 같은 스텝에서 끝난 요청들이 함께 돌아와 다시 함께 들어옵니다. baseline에서는 요청의 69 %가 직전 요청과 5 ms 안에 몰려 들어왔고, chunk 512에서는 0 %였습니다. 독립적으로 들어오는 트래픽(열린 부하, 초당 8개 포아송 도착)으로 다시 재 보니, 첫 토큰 시간 중앙값은 baseline 107 ms, chunk 512 121 ms로 **차이가 사라졌고**, 토큰 간격 p99 개선(101 → 60 ms)은 **그대로 남았습니다**. 닫힌 부하에서 본 첫 토큰 시간 개선은 측정 방식이 만든 것이었습니다.

![닫힌 부하 vs 열린 부하](docs/images/chunk_open_vs_closed.png)

전체 표: [`docs/results/featbench-2026-11-27.md`](docs/results/featbench-2026-11-27.md)

### 추측 디코딩

n-gram(프롬프트·출력에서 같은 패턴 찾기)과 draft 모델(Qwen2.5-0.5B)로 4토큰씩 추측하게 하고, 처리량을 baseline과 비교했습니다(3회 반복).

![추측 디코딩](docs/images/spec_decode.png)

| 동시 사용자 | n-gram | draft 모델 |
|---|---|---|
| 1명 | +61 % (수락률 19 %) | +48 % (수락률 76 %) |
| 8명 | +24 % | +14 % |
| 32명 | **−27 %** | **−25 %** |

(InstructCoder 기준)

- GPU가 한가할 때만 이득입니다. 동시 사용자가 많으면 GPU가 이미 바쁘고, 틀린 추측을 검증하는 비용만 남습니다.
- draft 모델은 더 잘 맞히지만(76 %) n-gram보다 느립니다. 0.5B면 본 모델(1.5B)의 3분의 1이라 추측 자체가 비쌉니다.
- **랜덤 토큰 입력은 추측 디코딩 측정에 쓰면 안 됩니다.** 출력 길이를 고정(`--ignore-eos`)하면 모델이 "000…"을 반복하고(출력 4-gram의 94~98 %가 반복), n-gram이 이를 쉽게 맞혀 이득이 +105 %로 부풀었습니다.
- draft 설정은 8GB에서 메모리가 모자라 `--max-num-seqs 64`로 띄웠습니다. 같은 값의 baseline(`baseline_s64`)은 baseline과 ±2 % 안이었습니다.
- 추측 디코딩을 켜면 토큰이 여러 개씩 한꺼번에 오기 때문에 토큰 간격(ITL)으로는 비교하지 않았습니다.

## 한계

- GPU 한 장, 1.5B 이하 모델, WSL2입니다. 큰 모델에서는 CUDA graph 효과가 작아지고 prefill 비중이 커질 것으로 보지만 재 보지 않았습니다.
- 스텝 시간은 클라이언트 쪽 토큰 도착 시각으로 복원해서, 스트리밍·네트워크 지연이 섞입니다. 짧은 스텝은 근삿값입니다.
- 정확도 비교는 토큰 확률만 봅니다. 과제 정답률(lm-eval 등)은 아직 붙이지 않았습니다.

## 라이선스

[Apache License 2.0](LICENSE)을 따릅니다.
