# API 명세 | NPU 라우터

라우터는 시험 실행기에서 기동하며 **127.0.0.1**에만 바인딩한다. 정책 변경·진단 경로는 시험 도구용 관리 API이며 인증 없는 외부 서비스로 공개하지 않는다.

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

## 백엔드가 제공해야 하는 인터페이스

| 경로 | 사용 목적 |
|---|---|
| `POST /v1/chat/completions` | 생성 및 SSE 응답. 시험은 usage, cache salt, EOS 및 template 설정을 사용하는 서빙 구현을 전제로 함 |
| `GET /v1/models` | 두 백엔드의 시험 모델 ID 일치 확인 |
| `GET /metrics?format=json` | `status=success`, `engine_running_requests`, `engine_waiting_requests`, `inflight_prompt_token_lengths`. 결측은 0으로 간주하지 않음 |
| `GET /metrics` | Prometheus 텍스트에서 엔진 재기동 여부와 논리 KV 캐시 설정 검증. 필요시 캐시 사용량·출력 토큰 증분 관측 |

## 실행기 계약

`python item6.py <단계>`: `validate` → `check` → `prepare` → `rr` → `bystander` → `compare` → `report`. 로컬 입력 구조 확인만 할 때는 `validate`만 사용한다. 결과 오류 시 종료 코드 2. 성공한 측정의 비교는 동일 세션·백엔드·예측기·해시 결과인지 검증한다. `report`가 내보내는 요청별 파일은 운영 검토용으로, 공개하기 전에 별도로 검토한다.

