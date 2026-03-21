import streamlit as st
import pandas as pd
import time
import os

st.set_page_config(layout="wide")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(rgba(0,0,20,0.85), rgba(0,0,40,0.95)),
    url("https://images.unsplash.com/photo-1502877338535-766e1452684a");
    background-size: cover;
}
.title {
    text-align:center;
    font-size:40px;
    color:cyan;
}
.panel {
    background: rgba(20,30,60,0.8);
    padding:20px;
    border-radius:15px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🚦 Urban Pulse</div>', unsafe_allow_html=True)

file_path = os.path.join(os.getcwd(), "data", "traffic_data.csv")

while True:
    try:
        df = pd.read_csv(file_path)
        latest = df.iloc[-1]["density"]

        col1, col2, col3 = st.columns([1,2,1])

        with col1:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.metric("Density", latest)
            st.line_chart(df["density"])
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.subheader("Traffic View")
            st.image("https://images.unsplash.com/photo-1493246507139-91e8fad9978e")
            st.markdown('</div>', unsafe_allow_html=True)

        with col3:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            if latest > 20:
                st.error("Heavy Traffic")
            elif latest > 10:
                st.warning("Moderate Traffic")
            else:
                st.success("Smooth Traffic")
            st.markdown('</div>', unsafe_allow_html=True)

    except:
        pass

    time.sleep(2)