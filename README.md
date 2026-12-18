# BYSTANDER NPU · AI반도체 자원분해 및 자원풀링

과제 **AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발(RS-2025-02220502)**의 고려대학교 담당 성능지표 중 **항목 6: 작업 처리량 개선율**을 위한 NPU 라우팅·측정 구현이다. [BYSTANDER 논문](https://doi.org/10.1109/CLOUD72782.2026.00037)의 지연 예측 기반 선택을 NPU 백엔드에 적용했다. [GPU 논문 코드](https://github.com/byStander9/BYSTANDER-Heterogeneous-LLM-Inference-Scheduling)는 별도 유지한다.

## 빠른 시작

1. [설치 가이드](docs/installation.md)에 따라 의존성을 설치하고 `config/`의 두 JSON 파일과 시험 입력을 준비한다.
2. Windows PowerShell에서 저장소 루트를 열고 다음 명령을 실행한다.

```powershell
.\.venv\Scripts\python.exe item6.py run
```

이 명령은 장비를 확인하고 RR과 BYSTANDER를 순서대로 실행한 후, `local/work/results/`에 비교 결과를 저장한다. **실장비와 가중치가 없으면** 설치 가이드의 오프라인 검증만 실행할 수 있다.

[설계서](docs/design.md) · [API 명세](docs/api.md) · [시험 결과](docs/test-results.md)

## 구현 범위

- NPU의 실행·대기 요청 상태 수집 및 유효성 확인
- RR과 게이트 기반 BYSTANDER 정책, GPU에서 실행되는 SLM 예측기 연동
- 동일한 240건·도착 일정에 대한 정책별 재생, SSE 종료 검증, 경로 및 성능 측정
- 집계·판정 CLI와 기술문서. 공식 현장 시험원 확인 UI는 이 배포본의 범위가 아니다

## 측정 방법과 실측 결과

같은 Qwen3-4B를 서빙하는 두 Rebellions ATOM Plus 백엔드에 정책별로 동일 240건을 1.1 req/s 고정 도착 계획으로 재생했다. 정상 완료 수를 정책 실행 기준 시각에서 마지막 정상 완료까지의 초로 나눠 작업 처리량을 계산한다.

| 2026-12-10 시험 도구 실측 | RR | BYSTANDER |
|---|---:|---:|
| 정상 완료 | 240/240 | 240/240 |
| 평균 E2E | 39.053 s | 31.513 s |
| P95 E2E | 114.954 s | 87.073 s |
| 작업 처리량 | 0.660546 req/s | **0.786408 req/s (+19.054%)** |

항목 6 시험 절차의 RR 대비 10% 기준을 해당 실측이 충족했다. 위 값은 현장 기록의 집계이며 이 패키지에서 새로 측정한 값이나 공인시험 성적서가 아니다.

실제 NPU 접속 주소·사설 설정·데이터·학습된 가중치·원본 로그는 포함하지 않는다. 실장비 재실행에는 승인된 별도 자산이 필요하다.

