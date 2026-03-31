import streamlit as st
from main import create_rag, query_rag, analyze_match

st.set_page_config(page_title="ATS Resume Analyzer", layout="wide")

st.title("🚀 ATS Resume Analyzer")

# Upload Resume
uploaded_file = st.file_uploader("📄 Upload Resume (PDF)")

# Ask question
query = st.text_input("💬 Ask something about your resume")

st.markdown("---")

# Job Description Section
st.subheader("📊 Job Description Matching")
job_description = st.text_area("Paste Job Description")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    db = create_rag("temp.pdf")

    # RAG Q&A
    if query:
        answer = query_rag(db, query)
        st.markdown("### 🧠 Answer")
        st.success(answer)

    # ATS Matching
    if job_description and st.button("🔍 Analyze Match"):

        result = analyze_match(db, job_description)

        import re
        match = re.search(r"Match Score:\s*(\d+\.?\d*)%", result)

        if match:
            score = float(match.group(1))
        else:
            score = 0

        st.markdown("## 📊 Match Score")

        # Color logic
        if score >= 75:
            st.success(f"🔥 {score}% — Strong Match")
        elif score >= 50:
            st.warning(f"⚠️ {score}% — Moderate Match")
        else:
            st.error(f"❌ {score}% — Weak Match")

        st.progress(int(score))

        st.markdown("---")

        # Display rest of result nicely
        st.markdown("## 📌 Analysis")

        sections = result.split("\n\n")
        for section in sections:
            if "Missing Skills" in section:
                st.markdown("### ❌ Missing Skills")
                st.markdown(section.replace("Missing Skills:", "").strip())

            elif "Strengths" in section:
                st.markdown("### ✅ Strengths")
                st.markdown(section.replace("Strengths:", "").strip())

            elif "Suggestions" in section:
                st.markdown("### 💡 Suggestions")
                st.markdown(section.replace("Suggestions:", "").strip())
