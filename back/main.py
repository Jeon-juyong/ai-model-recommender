"""
AI 모델 선택 도우미 - FastAPI 백엔드
사용자의 데이터 특성과 목적을 입력받아 적합한 머신러닝/딥러닝 모델을 추천한다.
추천 로직은 데이터 종류를 1차 기준으로 분기하고,
목적/데이터 양/해석 가능성/GPU 여부로 세부 조정하는 규칙 기반 방식이다.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="AI 모델 선택 도우미 API", version="1.0.0")

# Streamlit 등 다른 출처에서의 호출을 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendRequest(BaseModel):
    data_type: str        # 정형(표) / 이미지 / 텍스트 / 시계열
    purpose: str          # 분류 / 회귀(예측) / 군집화 / 차원 축소
    data_size: str        # 적음 / 보통 / 많음
    interpretability: str  # 해석 중요 / 성능 우선
    gpu: str              # 가능 / 불가능


def recommend_model(req: RecommendRequest) -> dict:
    """입력 조건을 바탕으로 추천 모델 정보를 담은 dict를 반환한다."""
    dt = req.data_type
    purpose = req.purpose
    size = req.data_size
    interp = req.interpretability
    gpu = req.gpu

    # ---------- 1. 이미지 데이터 ----------
    if dt == "이미지":
        if gpu == "가능":
            return _build(
                model="CNN (합성곱 신경망)",
                category="딥러닝 / 컴퓨터 비전",
                difficulty=3,
                reason="이미지의 공간적 패턴을 합성곱 필터로 학습하기 때문에 분류·인식 과제에서 가장 강력합니다. "
                       "GPU가 있으면 학습 속도와 정확도를 모두 확보할 수 있습니다.",
                alternatives=["전이학습(ResNet, EfficientNet)", "Vision Transformer(ViT)"],
                tip="데이터가 적다면 처음부터 학습하기보다 사전학습 모델을 전이학습하는 편이 훨씬 효율적입니다.",
                keywords=["convolution", "pooling", "transfer learning"],
            )
        return _build(
            model="HOG + SVM (또는 경량 CNN)",
            category="전통 ML / 경량 비전",
            difficulty=2,
            reason="GPU가 없으면 큰 신경망 학습이 부담스럽습니다. 이미지에서 특징(HOG)을 뽑아 SVM으로 분류하면 "
                   "CPU 환경에서도 합리적인 성능을 낼 수 있습니다.",
            alternatives=["작은 CNN (MobileNet 계열)", "랜덤포레스트 + 특징 추출"],
            tip="CPU만 있다면 이미지 크기를 줄이고 특징 추출 기반으로 접근하는 것이 현실적입니다.",
            keywords=["feature extraction", "HOG", "support vector machine"],
        )

    # ---------- 2. 텍스트 데이터 ----------
    if dt == "텍스트":
        if purpose == "군집화":
            return _build(
                model="TF-IDF + K-means",
                category="비지도 학습 / NLP",
                difficulty=2,
                reason="문서를 TF-IDF 벡터로 바꾼 뒤 K-means로 묶으면 라벨 없이도 비슷한 문서끼리 군집화할 수 있습니다.",
                alternatives=["임베딩 + DBSCAN", "LDA 토픽 모델링"],
                tip="군집 개수(k)는 실루엣 점수로 비교하며 정하는 것이 좋습니다.",
                keywords=["TF-IDF", "clustering", "embedding"],
            )
        if gpu == "가능" and size in ("보통", "많음"):
            return _build(
                model="트랜스포머 기반 모델 (BERT 계열)",
                category="딥러닝 / NLP",
                difficulty=3,
                reason="문맥을 양방향으로 이해하는 트랜스포머는 텍스트 분류·예측에서 최고 수준의 성능을 냅니다. "
                       "데이터가 충분하고 GPU가 있을 때 진가를 발휘합니다.",
                alternatives=["DistilBERT(경량)", "TF-IDF + 로지스틱 회귀(베이스라인)"],
                tip="먼저 가벼운 베이스라인으로 성능 기준선을 잡은 뒤 트랜스포머로 끌어올리는 순서를 추천합니다.",
                keywords=["transformer", "attention", "fine-tuning"],
            )
        return _build(
            model="TF-IDF + 로지스틱 회귀 / 나이브 베이즈",
            category="전통 ML / NLP",
            difficulty=1,
            reason="데이터가 많지 않거나 GPU가 없을 때 가장 빠르고 안정적입니다. 텍스트 분류의 강력한 베이스라인이며 "
                   "해석도 비교적 쉽습니다.",
            alternatives=["TF-IDF + SVM", "단어 임베딩 + 로지스틱 회귀"],
            tip="나이브 베이즈는 학습이 매우 빨라 초기 실험용으로 특히 좋습니다.",
            keywords=["TF-IDF", "naive bayes", "logistic regression"],
        )

    # ---------- 3. 시계열 데이터 ----------
    if dt == "시계열":
        if gpu == "가능" and size == "많음":
            return _build(
                model="LSTM / GRU (순환 신경망)",
                category="딥러닝 / 시계열",
                difficulty=3,
                reason="시간 순서의 장기 의존성을 학습하는 데 강합니다. 데이터가 충분하고 GPU가 있으면 "
                       "복잡한 패턴까지 잡아낼 수 있습니다.",
                alternatives=["1D-CNN", "Temporal Fusion Transformer"],
                tip="과적합되기 쉬우니 검증 구간을 시간순으로 분리해 평가하세요.",
                keywords=["recurrent", "sequence", "long-term dependency"],
            )
        return _build(
            model="ARIMA / Prophet",
            category="통계 기반 시계열",
            difficulty=2,
            reason="데이터가 적당하거나 GPU가 없을 때 효과적입니다. 추세와 계절성을 통계적으로 모델링하며 "
                   "결과 해석이 직관적입니다.",
            alternatives=["지수평활법(Holt-Winters)", "XGBoost(시차 특징 사용)"],
            tip="Prophet은 휴일·계절성 처리가 자동화돼 있어 빠르게 결과를 보기 좋습니다.",
            keywords=["ARIMA", "seasonality", "trend"],
        )

    # ---------- 4. 정형(표) 데이터 ----------
    # 4-1. 군집화
    if purpose == "군집화":
        return _build(
            model="K-means (또는 DBSCAN)",
            category="비지도 학습",
            difficulty=2,
            reason="라벨 없이 데이터를 비슷한 그룹으로 묶을 때 가장 기본이 되는 방법입니다. "
                   "밀도 기반 군집이 필요하면 DBSCAN이 적합합니다.",
            alternatives=["DBSCAN", "계층적 군집화"],
            tip="K-means는 거리 기반이라 스케일링(표준화)을 먼저 해주는 것이 중요합니다.",
            keywords=["k-means", "centroid", "scaling"],
        )

    # 4-2. 차원 축소
    if purpose == "차원 축소":
        return _build(
            model="PCA (주성분 분석)",
            category="비지도 / 차원 축소",
            difficulty=2,
            reason="고차원 데이터를 분산을 최대한 보존하는 축으로 투영해 차원을 줄입니다. "
                   "전공에서 배운 SVD와 직접 연결되는 대표적인 기법입니다.",
            alternatives=["t-SNE(시각화)", "UMAP"],
            tip="시각화가 목적이면 t-SNE/UMAP, 전처리가 목적이면 PCA가 적합합니다.",
            keywords=["PCA", "SVD", "eigenvector"],
        )

    # 4-3. 회귀(예측)
    if purpose == "회귀(예측)":
        if interp == "해석 중요":
            return _build(
                model="선형 회귀 (Linear Regression)",
                category="전통 ML / 회귀",
                difficulty=1,
                reason="각 특성이 결과에 미치는 영향을 계수로 직접 해석할 수 있어 설명 가능성이 가장 높습니다.",
                alternatives=["릿지/라쏘 회귀", "결정 트리 회귀"],
                tip="다중공선성이 의심되면 릿지/라쏘로 규제를 넣어보세요.",
                keywords=["linear regression", "coefficient", "regularization"],
            )
        return _build(
            model="그래디언트 부스팅 회귀 (XGBoost / LightGBM)",
            category="앙상블 / 회귀",
            difficulty=2,
            reason="정형 데이터 예측에서 성능이 가장 뛰어난 축에 속합니다. 비선형 관계와 특성 간 상호작용을 잘 잡아냅니다.",
            alternatives=["랜덤포레스트 회귀", "신경망 회귀"],
            tip="성능이 좋은 대신 하이퍼파라미터 튜닝이 결과를 크게 좌우합니다.",
            keywords=["gradient boosting", "ensemble", "feature importance"],
        )

    # 4-4. 분류 (기본)
    if interp == "해석 중요":
        return _build(
            model="결정 트리 / 로지스틱 회귀",
            category="전통 ML / 분류",
            difficulty=1,
            reason="결정 규칙이나 계수를 사람이 직접 읽을 수 있어 '왜 이렇게 분류했는지' 설명하기 좋습니다.",
            alternatives=["로지스틱 회귀", "랜덤포레스트(특성 중요도)"],
            tip="결정 트리는 깊이를 제한해야 과적합을 막을 수 있습니다.",
            keywords=["decision tree", "logistic regression", "interpretability"],
        )
    if size == "많음":
        return _build(
            model="XGBoost / LightGBM",
            category="앙상블 / 분류",
            difficulty=2,
            reason="데이터가 많은 정형 분류 문제에서 성능과 효율이 모두 뛰어난 대표적 선택지입니다.",
            alternatives=["랜덤포레스트", "신경망(MLP)"],
            tip="범주형 변수가 많다면 LightGBM의 범주형 처리가 편리합니다.",
            keywords=["boosting", "ensemble", "tabular"],
        )
    return _build(
        model="랜덤포레스트 (Random Forest)",
        category="앙상블 / 분류",
        difficulty=2,
        reason="정형 데이터 분류에 안정적이고, 적당한 데이터 양에서도 과적합에 강하며 특성 중요도로 해석도 어느 정도 가능합니다.",
        alternatives=["XGBoost", "로지스틱 회귀"],
        tip="별다른 튜닝 없이도 좋은 베이스라인을 주는 무난한 첫 선택입니다.",
        keywords=["random forest", "bagging", "feature importance"],
    )


def _build(model, category, difficulty, reason, alternatives, tip, keywords) -> dict:
    """추천 결과 dict를 일관된 형태로 만든다."""
    return {
        "model": model,
        "category": category,
        "difficulty": difficulty,      # 1(쉬움) ~ 3(어려움)
        "reason": reason,
        "alternatives": alternatives,
        "tip": tip,
        "keywords": keywords,
    }


@app.get("/")
def health_check():
    """헬스 체크용 엔드포인트."""
    return {"status": "ok", "service": "AI 모델 선택 도우미 API"}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    """입력값을 받아 추천 결과를 JSON으로 반환한다."""
    result = recommend_model(req)
    return {"input": req.dict(), "recommendation": result}
