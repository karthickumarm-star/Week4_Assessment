
import os
import json
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai

load_dotenv()

st.set_page_config(page_title="AI Resume Analyzer")

st.title("AI Resume Analyzer")
st.write("Upload your resume and analyze your skills using Gemini AI.")

uploaded_file = st.file_uploader("Upload Resume PDF", type=["pdf"])

if uploaded_file is not None:

    if st.button("Analyze Resume"):

        try:
            reader = PdfReader(uploaded_file)
            resume_text = ""

            for page in reader.pages:
                resume_text += page.extract_text() or ""

            if not resume_text.strip():
                st.error("No readable text found in PDF.")
                st.stop()

            api_key = os.getenv("GEMINI_API_KEY")

            if not api_key:
                st.error("Gemini API key is missing.")
                st.stop()

            client = genai.Client(api_key=api_key)

            prompt = f"""
            Analyze this resume and return JSON only.

            Extract:
            1. Candidate name
            2. Email
            3. Technical skills
            4. Experience
            5. Resume score out of 100
            6. Score reasoning
            7. Missing skills or improvements

            Evaluate only job-related information.
            Do not use age, gender, religion or personal details.
            Do not make final hiring decisions.

            JSON format:
            {{
                "name": "Candidate Name",
                "email": "email@example.com",
                "skills": ["Python", "SQL"],
                "experience": "2 years",
                "score": 80,
                "reasoning": "Good technical skills",
                "improvements": ["Add projects"]
            }}

            Resume:
            {resume_text}
            """

            response = client.models.generate_content(
                model="gemini-3.8-flash",
                contents=prompt,
                config={
                    "response_mime_type": "application/json"
                }
            )

            result = json.loads(response.text)

            st.success("Resume analyzed successfully!")

            st.subheader("Structured Output")
            st.json(result)

            st.subheader("Resume Score")
            st.progress(
                max(0, min(100, int(result["score"])))
            )
            st.write(str(result["score"]) + " / 100")

            st.subheader("Score Reasoning")
            st.write(result["reasoning"])

            st.subheader("Improvements")
            st.write(result["improvements"])

        except Exception as e:
            st.error("Unable to analyze resume.")
            st.write(str(e))

else:
    st.info("Please upload a PDF resume.")
