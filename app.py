import streamlit as st
import pickle
import pdfplumber
import re
import pandas as pd
import base64

def add_bg_from_local(image_file):
    with open(image_file, "rb") as image:
        encoded = base64.b64encode(image.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
st.set_page_config(
    page_title="Smart Resume Screening System",
    page_icon="📄",
    layout="wide"
)
add_bg_from_local("images/bg.jpg")


# Load model
model = pickle.load(
    open("model/model.pkl", "rb")
)

vectorizer = pickle.load(
    open("model/vectorizer.pkl", "rb")
)

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

# Extract PDF text
def extract_text(pdf_file):

    text = ""

    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""

    return text

col1, col2, col3 = st.columns([1,2,1])

with col2:

    st.markdown("""
    <h1 style='
    text-align:center;
    background: linear-gradient(90deg,#38bdf8,#a855f7);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    font-size:60px;
    font-weight:bold;
    '>
    Smart Resume Screening System
    </h1>
    """, unsafe_allow_html=True)

  
    st.markdown("""
<style>

[data-testid="stFileUploader"]{
    max-width:700px;
    margin:auto;
}

</style>
""", unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Upload Resumes",
        type=["pdf"],
        accept_multiple_files=True
    )

col1,col2,col3 = st.columns([2,1,2])

with col2:
    start = st.button(
        "🚀 Start Screening",
        use_container_width=True
    )

if uploaded_files and start:
 with st.spinner("🔍 Screening resumes... Please wait"):
    results = []

    for file in uploaded_files:

        resume_text = extract_text(file)

        cleaned = clean_text(resume_text)

        vector = vectorizer.transform([cleaned])

        prediction = model.predict(vector)

        results.append({
            "Resume": file.name,
            "Predicted Role": prediction[0]
        })

 df = pd.DataFrame(results)

 roles = sorted(df["Predicted Role"].unique().tolist())

 roles.insert(0, "All")

 selected_role = st.selectbox(
    "🎯 Filter by Role",
    roles
 )

  # Filter data
 if selected_role == "All":
    filtered_df = df
 else:
    filtered_df = df[
        df["Predicted Role"] == selected_role
    ]

 # Reset numbering
 filtered_df = filtered_df.reset_index(drop=True)
 filtered_df.index = filtered_df.index + 1

 # Display
 st.success("✅ Screening Completed")

 st.dataframe(
    filtered_df,
    use_container_width=True
 )

 st.metric(
    "📄 Total Candidates Shown",
    len(filtered_df)
 )