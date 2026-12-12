import json
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from cv_analyzer import CVAnalyzer

# Load environment variables from .env
load_dotenv(override=True)

st.set_page_config(
    page_title="AI HR — CV Screening & Parser",
    page_icon="📄",
    layout="wide",
)

st.title("📄 AI HR: CV Parser & Job Screening")
st.markdown("Upload one or more PDF resumes, enter a job description, and get a structured evaluation report.")

# --- Sidebar Settings ---
with st.sidebar:
    st.header("⚙️ Settings")
    env_key = os.getenv("OPENAI_API_KEY", "")
    api_key_input = st.text_input(
        "OpenAI API Key",
        value=env_key,
        type="password",
        help="Automatically loaded from .env, but can be overridden here.",
    )
    model_choice = st.selectbox(
        "OpenAI Model",
        options=["gpt-4o-mini", "gpt-4o"],
        index=0,
    )
    do_parse = st.checkbox("Extract structured CV data (contacts, stack, experience)", value=True)
    st.divider()
    st.caption("API key loaded from .env ✅" if env_key else ".env file not found or key is empty ⚠️")

# --- Main Workspace ---
col_left, col_right = st.columns([1, 1])

with col_left:
    uploaded_files = st.file_uploader(
        "1. Upload PDF Resumes",
        type=["pdf"],
        accept_multiple_files=True,
    )

with col_right:
    job_description = st.text_area(
        "2. Job Description (optional, for candidate scoring)",
        height=180,
        placeholder="Paste job requirements, tech stack, and responsibilities to get a match score (0-100) and interview questions...",
    )

analyze_btn = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

# --- Processing Logic ---
if analyze_btn:
    if not api_key_input:
        st.error("Please provide an OpenAI API Key in `.env` or in the sidebar.")
        st.stop()

    if not uploaded_files:
        st.warning("Please upload at least one PDF file.")
        st.stop()

    if not do_parse and not job_description.strip():
        st.warning("Please enable CV structure parsing or enter a job description.")
        st.stop()

    analyzer = CVAnalyzer(api_key=api_key_input, model=model_choice)
    results = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Analyzing ({idx + 1}/{len(uploaded_files)}): {uploaded_file.name}...")
        try:
            res = analyzer.process_bytes(
                filename=uploaded_file.name,
                file_bytes=uploaded_file.read(),
                do_parse=do_parse,
                job_text=job_description,
            )
            results.append(res)
        except Exception as e:
            results.append({"file": uploaded_file.name, "error": str(e)})

        progress_bar.progress((idx + 1) / len(uploaded_files))

    status_text.text("Analysis complete!")

    # Sort by match score if a job description was provided
    if job_description.strip():
        results.sort(
            key=lambda x: (x.get("job_match") or {}).get("match_score", -1),
            reverse=True,
        )

    st.session_state["results"] = results

# --- Display Results ---
if "results" in st.session_state and st.session_state["results"]:
    results = st.session_state["results"]
    st.divider()
    st.subheader("📊 Candidate Summary Table")

    table_rows = []
    for item in results:
        parsed = item.get("parsed_cv") or {}
        contacts = parsed.get("contacts") or {}
        match = item.get("job_match") or {}

        contacts_str = ", ".join(
            filter(None, [contacts.get("email"), contacts.get("phone"), *contacts.get("telegram_or_links", [])])
        )

        table_rows.append(
            {
                "File": item.get("file", ""),
                "Full Name": contacts.get("full_name") or "—",
                "Match Score (%)": match.get("match_score", None),
                "Verdict": match.get("verdict", "—"),
                "Experience (yrs)": parsed.get("total_experience_years", None),
                "Contacts": contacts_str or "—",
                "Tech Stack": ", ".join(parsed.get("tech_stack", [])),
                "Error": item.get("error", ""),
            }
        )

    df = pd.DataFrame(table_rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Export Buttons
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        csv_data = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 Download Summary Table (CSV)",
            data=csv_data,
            file_name="candidates_report.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl_col2:
        json_data = json.dumps(results, ensure_ascii=False, indent=2).encode("utf-8")
        st.download_button(
            label="📥 Download Full Report (JSON)",
            data=json_data,
            file_name="candidates_full.json",
            mime="application/json",
            use_container_width=True,
        )

    # Detailed Candidate Cards
    st.subheader("🔍 Detailed Candidate Breakdown")
    for item in results:
        parsed = item.get("parsed_cv") or {}
        match = item.get("job_match") or {}
        contacts = parsed.get("contacts") or {}

        name_label = contacts.get("full_name") or item.get("file")
        score_label = f" — {match['match_score']}/100 ({match['verdict']})" if "match_score" in match else ""

        with st.expander(f"👤 {name_label}{score_label}"):
            if "error" in item:
                st.error(f"Processing error: {item['error']}")
                continue

            if match:
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown("**✅ Matching Skills:**")
                    for s in match.get("matching_skills", []):
                        st.markdown(f"- {s}")
                with c2:
                    st.markdown("**⚠️ Missing Requirements:**")
                    for m in match.get("missing_requirements", []):
                        st.markdown(f"- {m}")
                with c3:
                    st.markdown("**🚩 Red Flags:**")
                    for rf in match.get("red_flags", []):
                        st.markdown(f"- {rf}")

                if match.get("interview_questions"):
                    st.markdown("**💬 Suggested Interview Questions:**")
                    for q in match["interview_questions"]:
                        st.markdown(f"1. {q}")

            if parsed:
                st.markdown("---")
                st.markdown(f"**Summary:** {parsed.get('summary', '')}")
                st.markdown(f"**Location:** {contacts.get('location') or 'Not specified'}")
                if parsed.get("experience"):
                    st.markdown("**Work Experience:**")
                    for exp in parsed["experience"]:
                        st.markdown(f"- **{exp['position']}** at *{exp['company']}* ({exp['period']})")
