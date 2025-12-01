
# --- Add this near the top of your Streamlit app ---
import streamlit as st, pathlib

def inject_local_css(path: str):
    css = pathlib.Path(path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

# Call it with the path to pink.css (after you copy it into your project root):
inject_local_css("pink.css")
