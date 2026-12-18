# BYSTANDER NPU | LLM 추론 라우팅 및 처리량 시험

두 Rebellions ATOM Plus 백엔드에서 LLM 추론 요청을 분배하고, 순환 분배(RR)와 지연 예측 기반 BYSTANDER의 작업 처리량을 비교한다. 이 저장소는 **AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발(RS-2025-02220502)** 과제의 고려대학교 담당 **시험항목 6: 작업 처리량 개선율**에 해당한다.

2026년 12월 10일 시험 기록에서 두 정책 모두 240건을 정상 완료했고, 처리량은 RR **0.660546 req/s**에서 BYSTANDER **0.786408 req/s**로 **19.054% 개선**됐다. 이 수치는 저장소 정리 후 다시 측정한 값이 아니며 공인시험 성적서 자체도 아니다.

**바로 시작:** 장비 없이 확인하려면 [설치 및 오프라인 확인](#installation)의 4.1을 따른다. 실장비와 승인된 입력이 준비되어 있으면 4.2~4.4를 따른다. 비교 실행 명령은 `item6.py run`이다.

## 목차

1. [과제 범위와 저장소 구성](#scope)
2. [시스템 설계와 라우팅 정책](#design)
3. [API 명세](#api)
4. [설치와 단계별 실행](#installation)
5. [시험 조건과 실측 결과](#results)

<a id="scope"></a>

## 1. 과제 범위와 저장소 구성

| 구성 | 역할 |
|---|---|
| [`item6.py`](item6.py) | 장비 확인, 동일 워크로드의 정책별 실행, 결과 비교 |
| [`runtime/frozen/router_live.py`](runtime/frozen/router_live.py) | NPU 상태 수집, 백엔드 선택, 요청 및 스트리밍 응답 중계 |
| [`runtime/frozen/features.py`](runtime/frozen/features.py) | 예측기 입력 생성과 지연시간 값 변환 |
| [`runtime/run.py`](runtime/run.py) | 요청 재생, SSE 완료 검증, 지연·처리량 계측 |
| [`config/`](config/) | 라우터와 SLM 예측기 설정 예시 |
| [`tools/prepare_trace.py`](tools/prepare_trace.py) · [`tests/`](tests/) | 입력 검증·해시 생성 및 오프라인 회귀 테스트 |

관련 연구는 [BYSTANDER 논문](https://doi.org/10.1109/CLOUD72782.2026.00037)과 [별도 GPU 연구 저장소](https://github.com/byStander9/BYSTANDER-Heterogeneous-LLM-Inference-Scheduling)를 참고한다. 이 저장소에는 NPU 비교 구현과 측정 코드만 포함한다. 실제 서버 주소, 예측기 가중치, 원본 요청·로그, 현장 시험원 확인 UI는 포함하지 않는다.

<a id="design"></a>

## 2. 시스템 설계와 라우팅 정책

백엔드의 현재 작업량과 요청별 특성을 이용하여 LLM 추론 요청을 배정한다. 순환 분배(RR)는 대기열이나 처리시간 차이를 반영하지 않아, 처리 여력이 작은 백엔드에 대기가 누적될 수 있다. BYSTANDER는 부하가 높을 때 종단 간 처리시간을 예측해 느릴 것으로 판단되는 후보를 제외하고, 남은 후보에서 대기열이 짧은 쪽을 선택한다. 적용 지점은 **서빙 엔진 바깥의 요청 라우터**다. 모델 내부 연산, 연속 배칭, 가속기 메모리 관리와 물리 자원 분할을 변경하지 않는다.

### 시스템 구조

```mermaid
flowchart LR
  C["시험 클라이언트<br/>요청 생성·결과 측정"]
  R["추론 라우터<br/>RR / BYSTANDER"]
  M["백엔드 상태 수집기"]
  P["SLM 지연 예측기"]
  A["백엔드 1<br/>vLLM 서빙"]
  B["백엔드 2<br/>vLLM 서빙"]
  O["측정 결과<br/>요청·정책별 집계"]
  C -->|동일 요청 및 도착 일정| R
  A -. 상태 .-> M
  B -. 상태 .-> M
  M -->|실행·대기 상태| R
  R <-->|요청 특성과 상태 / 후보별 예측 지연| P
  R -->|선택된 백엔드에만 전달| A
  R -->|선택된 백엔드에만 전달| B
  A -. 응답 .-> R
  B -. 응답 .-> R
  R -. 응답 전달 .-> C
  C --> O
```

| 구성요소 | 책임 |
|---|---|
| 시험 클라이언트 | 정책별로 같은 요청과 도착 계획을 재생하고 응답 시간을 측정 |
| 상태 수집기 | 백엔드별 실행·대기 요청 수 등 추론 엔진의 상태를 수집. 측정 불능 상태를 유휴 상태로 해석하지 않음 |
| SLM 예측기 | 라우터 PC에서 NPU별 단일 출력 모델을 로드한다. 게이트가 켜지면 각 모델에 요청과 해당 NPU 상태를 넣어 순차적으로 지연을 예측한다. NPU에서 사용자 응답을 생성하는 서빙 모델과 별개 |
| 추론 라우터 | 정책 결정, 백엔드 선택, HTTP 요청 전달, 응답 스트리밍 중계 |
| 추론 백엔드 | 모델 로드, 엔진 스케줄링, KV 캐시 관리, 토큰 생성 |
| 시험 실행기 | 시험 조건 확인, 정책별 진행 및 종료 관리, 정상 완료 수·응답 시간·처리량 산출 |

### 요청당 의사결정

1. 요청을 수신하고 현재 라우팅 정책을 확인한다. **RR**은 후보를 정해진 순서로 돌아가며 선택한다.
2. **BYSTANDER**는 정상 완료 요청의 최근 백엔드 지연을 관찰한다. NPU 시험판의 게이트가 꺼져 있으면 예측 없이 대기 중인 요청이 가장 적은 백엔드를 고른다. 정상 완료 20건이 쌓인 뒤 최근 20건의 백엔드 전달부터 완료까지 소요된 지연의 평균이 15초를 초과하면 켜고, 10초 미만이면 끈다. 10~15초에서는 기존 상태를 유지한다. 이 기준에는 예측 시간 자체를 포함하지 않는다.
3. 게이트가 켜지고 상태가 유효하면 후보별 종단 간 지연을 예측한다. 가장 빠른 예측값과 다른 후보의 차이를 이용하여 지속적인 지연 격차가 있는 후보를 제외한다. Fisher–Jenks는 누적된 **예측 격차**를 두 구간으로 나누는 데 사용한다. 예측 지연 자체를 두 그룹으로 나누는 것이 아니다.
4. 남은 후보 안에서 대기 중인 요청이 가장 적은 백엔드를 고른다. 예측 오류나 오래된 상태가 있으면 구현의 대체 경로를 사용하고, 게이트가 켜진 것과 실제 예측을 사용한 것은 로그에서 구분한다.
5. 선택된 백엔드의 응답을 클라이언트에 전달한다. 시험 클라이언트는 정상 완료 및 소요 시간을 기록한다. 정책 초기화·변경은 요청이 모두 끝난 뒤에 수행한다.

### 논문용 GPU 구현과 과제용 NPU 구현

| 구분 | 공개 연구 저장소 | NPU 시험판 |
|---|---|---|
| 실행 코드 | `proxy/proxy_server.py`, `client/proxy_request_qps.py` | `runtime/frozen/router_live.py`, `runtime/run.py`, `item6.py` |
| 백엔드 | 커스텀 vLLM 상태 API를 사용하는 GPU 서빙 환경 | Rebellions ATOM Plus 기반 Qwen3-4B 서빙 2개 |
| 공개 범위 | 논문용 GPU 실험은 기존 저장소에서 별도 관리 | `rr`, `bystander` 두 정책과 항목 6 측정 |
| 실험 입력 | 연구용 클라이언트 및 별도 데이터셋 | 같은 240건과 도착 일정으로 정책별 실행 |

논문의 GPU 구현은 단일 모델의 다중 출력을 사용하고, NPU 시험판은 백엔드별 단일 출력 모델을 사용한다. 이 저장소는 기존 시험 로직을 CLI로 정리한 배포본이며 현장 시험원 UI는 포함하지 않는다.

시험판은 동일한 모델을 두 NPU 백엔드에 배치하고, vLLM이 관리하는 **논리 KV 캐시 블록** 수를 다르게 두어 서빙 여유의 차이를 구성했다. 블록 수는 현재 남은 메모리 바이트나 NPU 물리 수량이 아니다.


<a id="api"></a>

## 3. API 명세

라우터는 시험 실행기가 `127.0.0.1:18779`에서 로컬로 기동한다. 정책 변경·진단 경로는 시험 도구용 관리 API이며 인증 없는 외부 서비스로 공개하지 않는다.

| 메서드·경로 | 입력 | 반환·동작 |
|---|---|---|
| `GET /health` | 없음 | `ready`, `predictor_loaded`. 준비 전 HTTP 503. 백엔드의 정상 완료는 별도 확인 |
| `GET /status` | 없음 | 정책·활성 요청·게이트·메트릭 스냅샷 상태. 내부 운영자용 |
| `GET /v1/models` | 없음 | 설정된 서빙 모델 ID |
| `POST /set_algorithm` | `algorithm` 필수: `rr` 또는 `bystander`. `seed`, `run_id` 선택 | 유효하지 않은 정책은 HTTP 400. 활성 요청이 있거나 예측기가 로드되지 않은 상태에서 BYSTANDER 선택 시 HTTP 409. 항목 6의 비교 대상은 RR과 BYSTANDER뿐 |
| `POST /v1/chat/completions` | 비어 있지 않은 `messages` 목록 필수. `model` 생략 시 설정 모델 사용. `stream` 지원. `X-Request-Id`를 지정하면 감사 기록에서 요청 연결 가능 | 백엔드 응답을 전달. 스트리밍 응답의 `X-Selected-Device`로 선택 장치를 확인. `messages`가 없거나 비어 있으면 HTTP 400 |

### 요청 예시

```json
{
  "model": "Qwen3-4B",
  "messages": [{"role": "user", "content": "Say hello in one sentence."}],
  "max_tokens": 128,
  "stream": true,
  "stream_options": {"include_usage": true}
}
```

시험 실행기는 첫 텍스트 또는 추론 텍스트와 SSE `[DONE]`, `finish_reason`(`stop` 또는 `length`), 유효한 토큰 사용량, 선택 백엔드를 확인한다. HTTP 200만으로 정상 종료를 판단하지 않는다.

### 백엔드가 제공해야 하는 인터페이스

| 경로 | 사용 목적 |
|---|---|
| `POST /v1/chat/completions` | 생성 및 SSE 응답. 시험은 usage, cache salt, EOS 및 template 설정을 사용하는 서빙 구현을 전제로 함 |
| `GET /v1/models` | 두 백엔드의 시험 모델 ID 일치 확인 |
| `GET /metrics?format=json` | `status=success`, `engine_running_requests`, `engine_waiting_requests`, `inflight_prompt_token_lengths`. 결측은 0으로 간주하지 않음 |
| `GET /metrics` | Prometheus 텍스트에서 엔진 재기동 여부와 논리 KV 캐시 설정 검증. 필요시 캐시 사용량·출력 토큰 증분 관측 |

### 실행기 계약

`python item6.py run`은 `check` → `prepare` → `rr` → `bystander` → `report` 순으로 실행한다. 단계별 실행은 진단용이며 로컬 입력 구조만 확인할 때는 `validate`를 사용한다. 결과 오류 시 종료 코드 2. 성공한 측정의 비교는 동일 세션·백엔드·예측기·해시 결과인지 검증한다. `report`가 내보내는 요청별 파일은 운영 검토용으로, 공개하기 전에 별도로 검토한다.

<a id="installation"></a>

## 4. 설치와 단계별 실행

### 4.1 의존성 설치 및 오프라인 확인

원 시험 환경은 Windows, Python 3.10.18, PyTorch 2.9.1+cu128이었다. 아래 명령은 Windows PowerShell에서 저장소 루트를 기준으로 실행한다. 먼저 Python 3.10 환경과 기본 의존성을 설치한다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

위 테스트는 NPU에 접속하지 않는다. 공개 예시 설정과 임시 합성 입력만 사용하므로, 실제 설정을 넣기 전에 실행한다. 장비가 없으면 이 단계까지만 진행하면 된다. 실장비를 실행할 때만 NVIDIA 드라이버·CUDA에 맞는 [PyTorch 빌드](https://pytorch.org/get-started/previous-versions/)를 같은 `.venv`에 추가로 설치한다. `requirements.txt`만 설치하면 PyTorch는 설치되지 않는다.

### 4.2 실장비와 설정 준비

1. 별도 제공받은 Rebellions ATOM Plus/vLLM-RBLN 백엔드 2개를 준비한다. 동일 Qwen3-4B 모델 ID, JSON 상태 API와 Prometheus 메트릭, SSE 사용량 필드를 확인한다. 이 구현은 항목 6 기준의 논리 KV 블록 수와 override 설정을 사전 확인한다.
2. 저장소의 `config/` 폴더에서 아래 두 JSON 파일을 실행 전에 직접 수정한다. 기본 경로에서는 파일 복사나 이름 변경이 필요 없다.
   - `config/router.json`: `backends[].base_url`과 `model_id`를 승인된 NPU 환경의 값으로 바꾼다. 라우터가 여기서 백엔드 주소와 추론 모델 ID, 모니터링·라우팅 설정을 읽는다.
   - `config/models.json`: `NPU1`, `NPU2`를 각각 해당 백엔드의 지연시간 예측기 디렉터리에 연결한다. 값은 **라우터가 실행되는 PC**에서 학습된 가중치와 토크나이저를 함께 읽을 수 있는 로컬 절대 경로다. 키는 `router.json`의 백엔드 이름과 일치해야 한다. 이 파일은 NPU가 서비스하는 Qwen3-4B 모델 설정이 아니다.
   - 공개 저장소에는 예시값만 유지한다. 두 파일은 Git 추적 대상이므로 실제 주소나 로컬 경로를 넣은 변경사항은 커밋하지 않는다. 실측 설정을 지속해서 쓸 때는 레포 밖의 별도 폴더에 동일한 이름의 두 파일을 두고, `BYSTANDER_NPU_CONFIG`에 그 **폴더**를 지정한다. 토큰은 공개 설정에 넣지 않는다.

### 4.3 시험 입력 준비 및 검증

권한을 확인한 시험 입력 `requests.jsonl`, `arrival_trace.jsonl`을 `local/inputs/`에 준비한다. 요청 행은 `sample_id`, `messages`, `max_tokens`를, 도착 행은 동일 ID, 0부터 시작하는 `index`, 초 단위 `offset_s`를 포함한다. 20건씩 묶은 그룹마다 128토큰 상한 16건과 1,024토큰 상한 4건이 필요하다. 원 실측을 재현하려면 같은 원본 입력이 필요하다.

각 파일의 첫 행 예시는 다음과 같다. 예시 한 행으로는 실장비를 실행할 수 없다.

`requests.jsonl`
```json
{"sample_id":"sample-001","messages":[{"role":"user","content":"Example request"}],"max_tokens":128}
```

`arrival_trace.jsonl`
```json
{"sample_id":"sample-001","index":0,"offset_s":0.0}
```

두 파일은 각각 240행이며 도착 시각은 `index / 1.1`초 기준이다. 아래 검증 도구로 입력 해시를 생성한다. 비공개 입력의 동일성 점검이며, 데이터 출처나 복제 권한을 증명하지 않는다.

```powershell
.\.venv\Scripts\python.exe tools/prepare_trace.py verify-and-seal --dir local/inputs
.\.venv\Scripts\python.exe item6.py validate
```

### 4.4 비교 실행 및 결과 확인

아래 명령 하나로 장비 확인, 새 세션 준비, RR → BYSTANDER 측정, 비교 보고서 저장까지 실행한다. 승인된 NPU로 실제 추론 요청을 보내므로, 측정할 시간이 충분하고 다른 사용자의 부하가 없는 환경에서 실행한다.

```powershell
.\.venv\Scripts\python.exe item6.py run
```

정책 실행 중 Ctrl+C로 중단할 수 있다. 중단하거나 실패하면 원인을 해결한 뒤 `run`으로 새 세션을 시작한다. 정상 종료하면 `local/work/results/<세션 ID>/`에 결과가 저장된다.

| 파일 | 내용 |
|---|---|
| `summary.md` | 정책별 완료 수, 평균·P95 지연, 처리량, 기준 대비 개선율 |
| `comparison.csv` · `comparison.json` | 정책별 수치와 기계 판독용 집계 |
| 정책별 `requests.csv`, `routing.json`, `telemetry.csv`, `summary.json` | 요청별 지연, 라우팅 결정 및 상태 기록. 공개 전 검토 필요 |

환경변수 `BYSTANDER_NPU_CONFIG`, `BYSTANDER_NPU_INPUTS`, `BYSTANDER_NPU_WORKDIR`로 경로를 별도 지정할 수 있다.

### 4.5 흔한 실행 문제

| 상황 | 확인할 내용 |
|---|---|
| 입력 파일이 없거나 `frozen_input_hash_mismatch` | `local/inputs/` 위치와 두 JSONL 파일을 확인한다. 파일을 수정했다면 새 입력 폴더에서 승인된 자료를 다시 검증한다. |
| `predictor_cuda_unavailable` | 라우터 PC의 드라이버와 가상환경에 설치된 CUDA용 PyTorch를 확인한다. 생성 모델은 NPU에서 실행되지만 예측기는 라우터 PC의 GPU를 사용한다. |
| `backend_cache_profile_mismatch` | 백엔드 메트릭에 노출된 논리 KV 블록 수와 override가 시험 조건과 일치하는지 확인한다. |
| `bystander_gate_never_used` | 해당 실행을 유효한 BYSTANDER 비교 결과로 사용하지 않는다. 승인된 부하, 상태 지표, 예측기 로딩과 라우팅 기록을 확인한다. |

합성 데이터는 `tools/prepare_trace.py make-offline-fixture`로 별도 폴더에 만들어 검증할 수 있다. 합성으로 표시된 입력은 실장비 시험 단계에서 거부한다. 이 CLI는 원 시험의 라우터·계측·판정 로직을 사용하지만 시험원 확인 화면과 외부 제출 기능을 제공하지 않는다.

<a id="results"></a>

## 5. 시험 조건과 실측 결과

2026년 12월 10일 항목 6 시험 도구의 실측 기록을 기준으로 한다. 이 문서는 당시 실측의 요약이며 공인시험 성적서나 과제 전체 목표의 달성 증명은 아니다. 새 패키지는 현장 시험 도구에서 사용한 라우팅·계측 로직의 등록용 정리본이며 이 수치를 새로 측정한 것이 아니다.

### 시험 조건

| 항목 | 설정 |
|---|---|
| 비교 정책 | RR / BYSTANDER |
| 추론 백엔드 | Rebellions ATOM Plus 기반 vLLM/RBLN 백엔드 2개, Qwen3-4B |
| 논리 KV 캐시 블록 | NPU1 770, NPU2 386. vLLM의 논리 KV 블록 설정으로 용량 차이를 구현 |
| 요청 구성 | 정책당 240건. 최대 출력 토큰 상한 128인 요청 192건, 상한 1,024인 요청 48건 |
| 도착 일정 | 동일한 고정 일정, 목표 도착률 1.1 req/s. 실제 완료 처리량과 별개 |
| 통제 조건 | 같은 모델·백엔드·요청·도착 일정. EOS 종료를 허용하고 정책을 순차 실행 |
| 판정 | 각 정책 240건 정상 완료, 해당 항목 6 시험 절차 기준 RR 대비 처리량 10% 이상 개선 |

### 결과

| 지표 | RR | BYSTANDER | 비교 |
|---|---:|---:|---:|
| 정상 완료 | 240 / 240 | 240 / 240 | 동일 |
| 평균 E2E 지연 | 39.053 s | 31.513 s | 19.31% 감소 |
| P95 E2E 지연 | 114.954 s | 87.073 s | 24.25% 감소 |
| 전체 처리 시간 | 363.336 s | 305.185 s | 16.00% 감소 |
| 작업 처리량 | 0.660546 req/s | 0.786408 req/s | **19.054% 개선** |

![RR과 BYSTANDER의 평균 및 P95 지연, 전체 처리 시간, 처리량](assets/item6-metrics.svg)

### 계산식과 해석

- 정책별 처리량(req/s) = 정상 완료 요청 수 ÷ 전체 처리 시간(초). 전체 처리 시간은 시험 실행기의 정책 시작 기준 시각부터 마지막 정상 완료까지이며, UI 조작·시험원 확인을 포함한 전체 행사 시간이나 두 정책 합계가 아니다.
- 처리량 개선율(%) = `(BYSTANDER 처리량 / RR 처리량 − 1) × 100`. 시험 도구는 반올림 전 값으로 계산한다. 집계 CSV의 표시 정밀도로 검산해도 소수점 셋째 자리까지 동일하다.
- E2E는 시험 클라이언트가 요청 실행을 시작한 시점부터 응답 처리를 완료할 때까지 잰다. P95는 정상 완료 요청 지연을 정렬해 선형 보간한다. 서버 내부 연산 시간이나 현장 노트북에서 발생한 WAN 지연만을 잰 값이 아니다.
- 위 조건에서 시험 도구의 10% 기준을 충족했다. 조직의 [과제 성능 목표](https://github.com/OKESTRO-AIResourcePooling#성능-목표)나 다른 연차·워크로드·리허설 결과와 동일시하지 않는다. 이 문서의 수치는 단일 실측 비교이며 반복 시험의 통계적 보장을 제공하지 않는다.

[실측 집계 CSV](assets/item6-summary.csv)
