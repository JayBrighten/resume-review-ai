
import os
import io
import json
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader
from docx import Document

# ---------- App Config ----------
st.set_page_config(page_title="Resume Reviewer AI (MVP)", page_icon="🧠", layout="centered")

st.title("🧠 Resume Reviewer AI — MVP")
st.write("Upload a resume (PDF/DOCX/TXT), optionally paste a job description, and get a structured summary + review.")

# Model + API Key
with st.expander("⚙️ Settings", expanded=False):
    default_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    model = st.text_input("OpenAI model", value=default_model, help="Examples: gpt-4o-mini, gpt-4o, gpt-5 (if available on your account)")
    st.caption("Tip: you can set an environment variable OPENAI_MODEL to change the default.")
st.caption("Make sure you have set the environment variable **OPENAI_API_KEY**.")

# ---------- Helpers ----------
def extract_text_from_pdf(file: io.BytesIO) -> str:
    reader = PdfReader(file)
    texts = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            # If a page fails to extract (e.g., scanned), skip it
            pass
    return "\n".join(texts).strip()

def extract_text_from_docx(file: io.BytesIO) -> str:
    doc = Document(file)
    return "\n".join([p.text for p in doc.paragraphs]).strip()

def extract_text(uploaded) -> str:
    name = uploaded.name.lower()
    data = uploaded.read()
    filelike = io.BytesIO(data)

    if name.endswith(".pdf"):
        return extract_text_from_pdf(filelike)
    elif name.endswith(".docx"):
        return extract_text_from_docx(filelike)
    elif name.endswith(".txt"):
        return filelike.getvalue().decode("utf-8", errors="ignore")
    else:
        raise ValueError("Unsupported file type. Please upload PDF, DOCX, or TXT.")

def build_prompt(resume_text: str, job_desc: str | None) -> str:
    jd = job_desc if job_desc and job_desc.strip() else "N/A"
    schema = {
        "candidate_overview": "1-3 sentence summary of the candidate",
        "years_of_experience": "Number (approx.)",
        "key_skills": ["Top 8-15 skills as short phrases"],
        "education": ["Highest degree(s) with institute if present"],
        "notable_achievements": ["Bulleted highlights with measurable impact if possible"],
        "red_flags_or_gaps": ["Potential concerns, gaps, or inconsistencies"],
        "role_fit_summary": "How well the candidate matches the job (if JD provided)",
        "fit_score_out_of_100": "Integer 0-100 (if JD provided, else null)",
        "suggested_interview_questions": ["5-8 targeted questions to probe depth"],
    }
    return f"""
You are an expert technical recruiter and resume analyst.
Read the RESUME TEXT and (optionally) JOB DESCRIPTION.
Return ONLY valid JSON that follows this schema (keys and types must match exactly). No backticks, no extra commentary.

JSON_SCHEMA = {json.dumps(schema, ensure_ascii=False, indent=2)}

RESUME_TEXT:
{resume_text[:120000]}

JOB_DESCRIPTION:
{jd}
"""

def call_openai(prompt: str, model: str) -> str:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    # Prefer Chat Completions for broad compatibility
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a meticulous, concise resume reviewer. Always return STRICT JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content

def safe_parse_json(text: str):
    try:
        # Try strict parse first
        return json.loads(text), None
    except Exception as e:
        # Heuristic: extract the first {...} block
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = text[start:end+1]
            try:
                return json.loads(candidate), None
            except Exception as e2:
                return None, f"JSON parse failed: {e2}"
        return None, f"JSON parse failed: {e}"

# ---------- UI ----------
uploaded = st.file_uploader("Upload resume (PDF / DOCX / TXT)", type=["pdf", "docx", "txt"])
job_desc = st.text_area("Optional: paste a job description for role-fit scoring")

if uploaded and st.button("Analyze Resume"):
    with st.spinner("Extracting text..."):
        try:
            resume_text = extract_text(uploaded)
        except Exception as ex:
            st.error(f"Failed to extract text: {ex}")
            st.stop()

    if not resume_text.strip():
        st.warning("No text detected. If this is a scanned PDF, you may need OCR. (Try converting to text first.)")
        st.stop()

    with st.spinner("Asking the AI..."):
        try:
            prompt = build_prompt(resume_text, job_desc)
            raw = call_openai(prompt, model=model)
        except Exception as ex:
            st.error(f"OpenAI API call failed: {ex}")
            st.stop()

    data, err = safe_parse_json(raw)
    if err:
        st.warning(err)
        st.subheader("Raw model output (for debugging)")
        st.code(raw)

    if data:
        st.subheader("Structured Review")
        st.json(data)

        # Download buttons
        md = []
        md.append(f"## Candidate Overview\n{data.get('candidate_overview','')}")
        md.append(f"## Years of Experience\n{data.get('years_of_experience','')}")
        md.append("## Key Skills\n" + "\n".join([f"- {s}" for s in data.get('key_skills', [])]))
        md.append("## Education\n" + "\n".join([f"- {s}" for s in data.get('education', [])]))
        md.append("## Notable Achievements\n" + "\n".join([f"- {s}" for s in data.get('notable_achievements', [])]))
        md.append("## Red Flags or Gaps\n" + "\n".join([f"- {s}" for s in data.get('red_flags_or_gaps', [])]))
        md.append(f"## Role Fit Summary\n{data.get('role_fit_summary','')}")
        md.append(f"## Fit Score out of 100\n{data.get('fit_score_out_of_100','')}")
        md.append("## Suggested Interview Questions\n" + "\n".join([f"- {q}" for q in data.get('suggested_interview_questions', [])]))
        md_text = "\n\n".join(md)

        st.download_button("⬇️ Download JSON", data=json.dumps(data, ensure_ascii=False, indent=2), file_name="resume_review.json")
        st.download_button("⬇️ Download Markdown", data=md_text, file_name="resume_review.md")
else:
    st.info("Upload a resume to begin. Tip: Start with a simple TXT resume to test quickly.")
