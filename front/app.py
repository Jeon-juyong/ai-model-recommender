"""
AI 모델 선택 도우미 - Streamlit 프론트엔드
사용자 입력을 받아 FastAPI 백엔드에 추천을 요청하고, 결과를 화면에 표시한다.
추천 계산은 절대 이 파일에서 하지 않고 반드시 FastAPI에 요청한다.
"""

import os
import requests
import streamlit as st

# 백엔드 주소. docker-compose 환경에서는 서비스 이름(back)으로 접근한다.
BACKEND_URL = os.getenv("BACKEND_URL", "http://back:8000")

st.set_page_config(page_title="AI 모델 선택 도우미", page_icon="🤖", layout="centered")

st.title("🤖 AI 모델 선택 도우미")
st.caption("데이터 특성과 목적을 입력하면 적합한 머신러닝/딥러닝 모델을 추천해 드립니다.")

st.divider()

# ---------- 사용자 입력 ----------
st.subheader("1️⃣ 데이터와 목적을 알려주세요")

col1, col2 = st.columns(2)
with col1:
    data_type = st.selectbox(
        "데이터 종류",
        ["정형(표)", "이미지", "텍스트", "시계열"],
        help="다루는 데이터가 어떤 형태인지 선택하세요.",
    )
    purpose = st.selectbox(
        "분석 목적",
        ["분류", "회귀(예측)", "군집화", "차원 축소"],
        help="모델로 무엇을 하고 싶은지 선택하세요.",
    )
    data_size = st.radio(
        "데이터 양",
        ["적음", "보통", "많음"],
        horizontal=True,
        help="적음(~1천), 보통(~10만), 많음(10만+) 정도의 기준입니다.",
    )

with col2:
    interpretability = st.radio(
        "무엇이 더 중요한가요?",
        ["해석 중요", "성능 우선"],
        help="결과를 설명할 수 있는 것이 중요한지, 정확도가 더 중요한지 선택하세요.",
    )
    gpu = st.radio(
        "GPU 사용 가능 여부",
        ["가능", "불가능"],
        horizontal=True,
        help="딥러닝 학습이 가능한 GPU 환경인지 선택하세요.",
    )

st.divider()

# ---------- 추천 요청 ----------
st.subheader("2️⃣ 추천 받기")

if st.button("🔍 모델 추천 받기", type="primary", use_container_width=True):
    payload = {
        "data_type": data_type,
        "purpose": purpose,
        "data_size": data_size,
        "interpretability": interpretability,
        "gpu": gpu,
    }
    try:
        with st.spinner("FastAPI 백엔드에 추천을 요청하는 중..."):
            res = requests.post(f"{BACKEND_URL}/recommend", json=payload, timeout=10)
            res.raise_for_status()
            data = res.json()
        rec = data["recommendation"]

        st.success("✅ 추천 결과가 도착했습니다!")

        # 핵심 결과
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(f"### 🎯 {rec['model']}")
            st.markdown(f"**분류:** {rec['category']}")
        with c2:
            stars = "⭐" * rec["difficulty"] + "☆" * (3 - rec["difficulty"])
            st.metric("학습 난이도", stars)

        # 추천 이유
        st.info(f"**추천 이유**\n\n{rec['reason']}")

        # 대안 모델
        st.markdown("**🔁 함께 고려할 만한 대안**")
        st.markdown(" · ".join(f"`{alt}`" for alt in rec["alternatives"]))

        # 실전 팁
        st.warning(f"💡 **시작 전 팁**  {rec['tip']}")

        # 학습 키워드
        st.markdown("**📚 더 찾아볼 키워드**")
        st.markdown(" ".join(f"`#{kw}`" for kw in rec["keywords"]))

        with st.expander("🔧 백엔드 원본 응답(JSON) 보기"):
            st.json(data)

    except requests.exceptions.RequestException as e:
        st.error(f"백엔드 요청에 실패했습니다. FastAPI 서버 상태를 확인해 주세요.\n\n```\n{e}\n```")

st.divider()
st.caption(f"Backend: {BACKEND_URL}  |  Streamlit → FastAPI 연결 데모")
