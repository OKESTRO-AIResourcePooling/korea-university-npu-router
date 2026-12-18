# 설치·실행 가이드 | 항목 6

## 1. 오프라인 검증

집계 검산은 Python 표준 라이브러리만 사용한다. 아래 구성 검사는 **NPU에 접속하지 않는다**.

원 시험 환경은 Windows, Python 3.10.18, PyTorch 2.9.1+cu128이었다. 실장비를 실행하려면 NVIDIA 드라이버·CUDA에 맞는 [PyTorch 빌드](https://pytorch.org/get-started/previous-versions/)를 먼저 골라 설치한다. Windows PowerShell에서 저장소 루트 기준:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe docs/results/verify_summary.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

테스트 입력은 임시 폴더에 합성한다. 실험용 프롬프트나 기존 비공개 설정을 읽지 않는다.

## 2. 실장비 실행 준비

1. 별도 제공받은 Rebellions ATOM Plus/vLLM-RBLN 백엔드 2개를 준비한다. 동일 Qwen3-4B 모델 ID, JSON 상태 API와 Prometheus 메트릭, SSE 사용량 필드를 확인한다. 이 구현은 항목 6 기준의 논리 KV 블록 수와 override 설정을 사전 확인한다.
2. 저장소의 `config/` 폴더에서 아래 두 JSON 파일을 실행 전에 직접 수정한다. 기본 경로에서는 파일 복사나 이름 변경이 필요 없다.
   - `config/router.json`: `backends[].base_url`과 `model_id`를 승인된 NPU 환경의 값으로 바꾼다. 라우터가 여기서 백엔드 주소와 추론 모델 ID, 모니터링·라우팅 설정을 읽는다.
   - `config/models.json`: `NPU1`, `NPU2`를 각각 해당 백엔드의 지연시간 예측기 디렉터리에 연결한다. 값은 **라우터가 실행되는 PC**에서 학습된 가중치와 토크나이저를 함께 읽을 수 있는 로컬 절대 경로다. 키는 `router.json`의 백엔드 이름과 일치해야 한다. 이 파일은 NPU가 서비스하는 Qwen3-4B 모델 설정이 아니다.
   - 공개 저장소에는 예시값만 유지한다. 두 파일은 Git 추적 대상이므로 실제 주소나 로컬 경로를 넣은 변경사항은 커밋하지 않는다. 실측 설정을 지속해서 쓸 때는 레포 밖의 별도 폴더에 동일한 이름의 두 파일을 두고, `BYSTANDER_NPU_CONFIG`에 그 **폴더**를 지정한다. 토큰은 공개 설정에 넣지 않는다.
3. 권한을 확인한 시험 입력 `requests.jsonl`, `arrival_trace.jsonl`을 `local/inputs/`에 준비한다. 요청 행은 `sample_id`, `messages`, `max_tokens`를, 도착 행은 동일 ID, 0부터 시작하는 `index`, 초 단위 `offset_s`를 포함한다. 20건씩 묶은 그룹마다 128토큰 상한 16건과 1,024토큰 상한 4건이 필요하다. 원 실측을 재현하려면 같은 원본 입력이 필요하다.
4. 아래 검증 도구로 입력 해시를 생성한다. 비공개 입력의 동일성 점검이며, 데이터 출처나 복제 권한을 증명하지 않는다.

```powershell
.\.venv\Scripts\python.exe tools/prepare_trace.py verify-and-seal --dir local/inputs
.\.venv\Scripts\python.exe item6.py validate
```

## 3. 정책 실행

다음 명령 중 `check`, `rr`, `bystander`는 승인된 NPU에 접속한다. 측정할 시간이 충분하고 다른 사용자의 부하가 없는 환경에서 진행한다.

```powershell
.\.venv\Scripts\python.exe item6.py check
.\.venv\Scripts\python.exe item6.py prepare
.\.venv\Scripts\python.exe item6.py rr
.\.venv\Scripts\python.exe item6.py bystander
.\.venv\Scripts\python.exe item6.py compare
.\.venv\Scripts\python.exe item6.py report
```

정책 실행 중 Ctrl+C로 중단할 수 있다. 중단·실패한 세션은 실측 비교로 이어가지 않고 `prepare`부터 새로 시작한다. 정상 종료하고 `report`까지 마치면 `local/work/results/<세션 ID>/` 아래에 `comparison.json`, `comparison.csv`, `summary.md`와 정책별 요청·라우팅·상태 집계가 저장된다. 환경변수 `BYSTANDER_NPU_CONFIG`, `BYSTANDER_NPU_INPUTS`, `BYSTANDER_NPU_WORKDIR`로 경로를 별도 지정할 수 있다.

합성 데이터는 `tools/prepare_trace.py make-offline-fixture`로 별도 폴더에 만들어 검증할 수 있다. 합성으로 표시된 입력은 실장비 시험 단계에서 거부한다. 이 CLI는 원 시험의 라우터·계측·판정 로직을 사용하지만 시험원 확인 화면과 외부 제출 기능을 제공하지 않는다.

