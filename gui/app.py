"""Team app. Pair 2 only provides the Image tab; Pair 1 and Pair 3 add their tabs here.
Run:  streamlit run gui/app.py"""
import streamlit as st
from image_tab import render_image_tab

st.set_page_config(page_title="ML Project", layout="wide")
st.title("Machine Learning Project")
tab_num, tab_img, tab_txt = st.tabs(["Numerical", "Image", "Text"])
with tab_num:
    st.info("Pair 1 adds the Numerical tab here (e.g. `render_numerical_tab()`).")
with tab_img:
    render_image_tab()
with tab_txt:
    st.info("Pair 3 adds the Text tab here (e.g. `render_text_tab()`).")
