import io
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field
from pypdf import PdfReader

load_dotenv(override=True)


class Contacts(BaseModel):
    full_name: Optional[str] = Field(None, description="Candidate's full name")
    email: Optional[str] = Field(None, description="Email address")
    phone: Optional[str] = Field(None, description="Phone number")
    telegram_or_links: List[str] = Field(default_factory=list, description="Telegram, GitHub, LinkedIn, or portfolio links")
    location: Optional[str] = Field(None, description="City / Location")


class WorkExperience(BaseModel):
    company: str = Field(..., description="Company name")
    position: str = Field(..., description="Job title / role")
    period: str = Field(..., description="Employment period (e.g., 2021-2024)")
    key_achievements: List[str] = Field(default_factory=list, description="Key responsibilities and achievements")


class ParsedCV(BaseModel):
    contacts: Contacts
    total_experience_years: Optional[float] = Field(None, description="Total commercial experience in years")
    tech_stack: List[str] = Field(default_factory=list, description="Technologies, languages, frameworks, and tools")
    experience: List[WorkExperience] = Field(default_factory=list, description="Work history")
    education: List[str] = Field(default_factory=list, description="Education and certifications")
    summary: str = Field(..., description="Brief professional summary (2-3 sentences)")


class JobMatchResult(BaseModel):
    match_score: int = Field(..., ge=0, le=100, description="Job match score from 0 to 100")
    verdict: str = Field(..., description="Final verdict: Strong Fit / Partial Fit / Not a Fit")
    matching_skills: List[str] = Field(default_factory=list, description="Matching skills and relevant experience")
    missing_requirements: List[str] = Field(default_factory=list, description="Missing skills or requirements from the job description")
    red_flags: List[str] = Field(default_factory=list, description="Potential risks or gaps in the CV")
    interview_questions: List[str] = Field(default_factory=list, description="3-5 targeted interview questions")


class CVAnalyzer:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        resolved_key = api_key or os.getenv("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError("OPENAI_API_KEY is missing. Add it to .env or enter it in the sidebar settings.")

        self.client = OpenAI(api_key=resolved_key)
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def extract_text(self, pdf_source: Union[Path, io.BytesIO]) -> str:
        try:
            reader = PdfReader(pdf_source)
            pages_text = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages_text).strip()
            if not text:
                raise ValueError("PDF is empty or contains scanned images without a text layer.")
            return text
        except Exception as e:
            raise RuntimeError(f"Failed to read PDF: {e}") from e

    def parse_to_json(self, text: str) -> ParsedCV:
        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Extract structured information from the candidate's CV. "
                        "Do not invent facts. If a field is missing, leave it null or empty."
                    ),
                },
                {"role": "user", "content": text},
            ],
            response_format=ParsedCV,
            temperature=0.1,
        )
        return completion.choices[0].message.parsed

    def match_with_job(self, cv_text: str, job_description: str) -> JobMatchResult:
        completion = self.client.beta.chat.completions.parse(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an experienced technical recruiter. Compare the candidate's CV "
                        "with the provided job description objectively. Highlight matching skills, "
                        "gaps, red flags, and suggest specific interview questions. "
                        "Reply in the language of the job description."
                    ),
                },
                {
                    "role": "user",
                    "content": f"=== JOB DESCRIPTION ===\n{job_description}\n\n=== CANDIDATE CV ===\n{cv_text}",
                },
            ],
            response_format=JobMatchResult,
            temperature=0.2,
        )
        return completion.choices[0].message.parsed

    def process_bytes(
        self,
        filename: str,
        file_bytes: bytes,
        do_parse: bool = True,
        job_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        cv_text = self.extract_text(io.BytesIO(file_bytes))
        record: Dict[str, Any] = {"file": filename}

        if do_parse:
            parsed = self.parse_to_json(cv_text)
            record["parsed_cv"] = parsed.model_dump()

        if job_text and job_text.strip():
            match = self.match_with_job(cv_text, job_text)
            record["job_match"] = match.model_dump()

        return record
