# 기술문서 | BYSTANDER NPU

- 과제: AI반도체 컴퓨팅 자원분해 및 자원풀링 기술 개발 (RS-2025-02220502)
- 범위: 고려대학교, LLM 추론 요청 라우팅 및 작업 처리량 비교(시험항목 6)
- 관련 연구: [BYSTANDER 논문](https://doi.org/10.1109/CLOUD72782.2026.00037) · [GPU용 별도 공개 연구 저장소](https://github.com/byStander9/BYSTANDER-Heterogeneous-LLM-Inference-Scheduling)

| 문서 | 내용 |
|---|---|
| [설계서](design.md) | 구성요소와 데이터 흐름, 정책 및 장애 시 동작 |
| [API 명세](api.md) | NPU 라우터, 백엔드, CLI 계약 |
| [설치 가이드](installation.md) | 준비 조건, 오프라인 검증, 실장비 재실행 |
| [시험 결과](test-results.md) | 12월 10일 실측, 계산식과 적용 범위 |
| [개발 이력](development.md) | 연구 코드와 시험 코드의 관계, 소스·데이터 범위 |

[검산 CSV](results/item6-summary.csv) · [오프라인 검산 도구](results/verify_summary.py)

