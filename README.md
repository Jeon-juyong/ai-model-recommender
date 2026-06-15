# 🤖 AI 모델 선택 도우미

데이터 특성과 분석 목적을 입력하면 적합한 머신러닝/딥러닝 모델을 추천해 주는 웹 애플리케이션입니다.

**Streamlit(프론트) → FastAPI(백엔드) → 추천 결과 반환 → Streamlit 화면 표시** 구조로 동작합니다.

## 🧩 구조

```
ai-model-recommender/
├── front/                # Streamlit 프론트엔드
│   ├── app.py            # 입력 UI + FastAPI 호출 + 결과 출력
│   ├── Dockerfile
│   └── requirements.txt
├── back/                 # FastAPI 백엔드
│   ├── main.py           # 추천 로직 + /recommend API
│   ├── Dockerfile
│   └── requirements.txt
├── docker-compose.yml    # 두 컨테이너를 함께 실행
├── .gitignore
└── README.md
```

- **Streamlit**: 데이터 종류·목적·데이터 양·해석 중요도·GPU 여부를 입력받고, 결과를 카드/별점/박스로 표시
- **FastAPI**: 입력값을 받아 규칙 기반으로 모델을 추천하고 JSON으로 반환
- 추천 계산은 **반드시 FastAPI에서만** 수행 (Streamlit은 계산하지 않음)

`POST /recommend`

요청 예시:
```json
{
  "data_type": "정형(표)",
  "purpose": "분류",
  "data_size": "많음",
  "interpretability": "성능 우선",
  "gpu": "불가능"
}
```

응답 예시:
```json
{
  "input": { ... },
  "recommendation": {
    "model": "XGBoost / LightGBM",
    "category": "앙상블 / 분류",
    "difficulty": 2,
    "reason": "...",
    "alternatives": ["랜덤포레스트", "신경망(MLP)"],
    "tip": "...",
    "keywords": ["boosting", "ensemble", "tabular"]
  }
}
```
