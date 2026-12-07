import os
import json
import re
import time
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="Hospital Agreement Reader",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #0f172a, #1e3a5f);
        color: white;
        margin-bottom: 1rem;
    }

    .hero h1 {
        margin: 0 0 .35rem 0;
        font-size: 2rem;
    }

    .hero p {
        margin: 0;
        opacity: .88;
    }

    .card {
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 1rem 1.1rem;
        background: white;
        box-shadow: 0 2px 10px rgba(15, 23, 42, .05);
        min-height: 105px;
    }

    .card-label {
        font-size: .78rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: .04em;
        margin-bottom: .35rem;
    }

    .card-value {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.35;
    }

    .source {
        font-size: .78rem;
        color: #64748b;
        margin-top: .45rem;
    }

    .fact {
        border-left: 4px solid #2563eb;
        padding: .7rem .9rem;
        background: #f8fafc;
        border-radius: 0 10px 10px 0;
        margin: .45rem 0;
    }

    .fact b {
        color: #0f172a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <h1>🏥 Hospital Agreement Reader</h1>
        <p>
            Upload a hospital or medical service agreement, extract exact
            commercial terms, and ask questions using the agreement itself.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# GEMINI CLIENT
# ============================================================

def get_client():
    if not GEMINI_API_KEY:
        st.error(
            "GEMINI_API_KEY is missing. Add GEMINI_API_KEY=your_api_key "
            "to the .env file and restart Streamlit."
        )
        st.stop()

    return genai.Client(api_key=GEMINI_API_KEY)


# ============================================================
# AGREEMENT ANALYSIS INSTRUCTIONS
# ============================================================

SYSTEM_PROMPT = r"""
You are a precise Hospital Medical Service Agreement Analyzer.

Your job is document extraction, not legal advice.

The uploaded PDF may be long and may contain scanned/image pages.

Read the COMPLETE PDF, including:

- Title page
- Opening paragraphs
- Party definitions
- Recitals
- Main clauses
- Schedules
- Annexures
- Share tables
- Deductible tables
- Payment clauses
- Commercial terms
- Signature pages

FACTUAL ACCURACY RULES:

1. NEVER invent a fact.

2. Before saying "Not found in agreement", carefully check:
   - title page
   - first pages
   - opening paragraphs
   - party definitions
   - signature block
   - schedules
   - annexures

3. For hospital_name:
   Identify the actual hospital/medical facility party.

   DO NOT assume that "First Party" means the hospital.

   Use the actual legal/entity name written in the agreement.

4. For other_party_name:
   Identify the ACTUAL NAME of the other contracting party.

   NEVER return generic text such as:
   - "Other Party"
   - "Second Party"
   - "Healthcare Company"
   - "Service Provider"

   if the agreement contains the actual entity name.

5. Preserve names, percentages, amounts, dates and timelines exactly
   as written in the agreement.

6. If a percentage is mentioned, explain what amount it applies to ONLY
   if the agreement explicitly states the base.

7. If a commercial term appears in an annexure, use the annexure wording
   and mention the relevant annexure/section as the source.

8. Every important extracted value should have a short source such as:
   - Clause 5
   - Clause 8.2
   - Annexure A
   - Page 1
   - Opening paragraph

9. If two different clauses contain different terms, report BOTH.
   Do not silently choose one.

10. Never guess missing information.

11. Do not use general knowledge to fill missing agreement information.

12. The output must be based ONLY on the uploaded agreement.

13. If the actual name of a party is clearly available anywhere in the
    agreement, use that exact name instead of a generic label.

Return ONLY valid JSON with exactly this structure:

{
  "basic_details": {
    "agreement_title": {
      "value": "",
      "source": ""
    },
    "hospital_name": {
      "value": "",
      "source": ""
    },
    "other_party_name": {
      "value": "",
      "source": ""
    },
    "execution_date": {
      "value": "",
      "source": ""
    },
    "effective_date": {
      "value": "",
      "source": ""
    },
    "expiry_date": {
      "value": "",
      "source": ""
    },
    "term": {
      "value": "",
      "source": ""
    }
  },

  "financial_reconciliation": {
    "hospital_share": {
      "value": "",
      "source": ""
    },
    "other_party_share": {
      "value": "",
      "source": ""
    },
    "settlement_basis": {
      "value": "",
      "source": ""
    },
    "settlement_amount_definition": {
      "value": "",
      "source": ""
    },
    "deductions": {
      "value": "",
      "source": ""
    },
    "exclusions": {
      "value": "",
      "source": ""
    },
    "TPA_insurance_rules": {
      "value": "",
      "source": ""
    },
    "cash_case_rules": {
      "value": "",
      "source": ""
    },
    "billing_frequency": {
      "value": "",
      "source": ""
    },
    "payment_timeline": {
      "value": "",
      "source": ""
    },
    "reconciliation_rules": {
      "value": "",
      "source": ""
    }
  },

  "hospital_responsibilities": [],

  "second_party_responsibilities": [],

  "payment_and_invoicing": [],

  "important_clauses": {
    "termination": {
      "value": "",
      "source": ""
    },
    "termination_notice": {
      "value": "",
      "source": ""
    },
    "renewal": {
      "value": "",
      "source": ""
    },
    "confidentiality": {
      "value": "",
      "source": ""
    },
    "indemnity": {
      "value": "",
      "source": ""
    },
    "dispute_resolution": {
      "value": "",
      "source": ""
    },
    "jurisdiction": {
      "value": "",
      "source": ""
    },
    "doctor_hiring_restriction": {
      "value": "",
      "source": ""
    },
    "force_majeure": {
      "value": "",
      "source": ""
    }
  },

  "reconciliation_summary": [],

  "points_to_check": [],

  "simple_summary": ""
}

For list items, keep each item factual and concise.

If something is genuinely absent after checking the agreement carefully,
use:

"value": "Not found in agreement"

and source:

"Not located"
"""


ANALYSIS_PROMPT = r"""
Analyze this COMPLETE hospital medical service agreement.

First identify BOTH contracting parties.

Then determine which party is the hospital/medical facility.

IMPORTANT:
Use the actual legal/entity names written in the agreement.

Do NOT call a party "Other Party" if the actual party name is available.

Extract the commercial terms most useful for AR/AP and reconciliation work.

Pay special attention to:

- Actual hospital/entity name
- Actual other contracting party/entity name
- Execution date
- Effective date
- Expiry date
- Agreement term
- Hospital share
- Other party share
- Settlement amount
- Definition of settlement amount
- Settlement basis
- Deductible
- Deductions
- Exclusions
- TPA rules
- Insurance rules
- Cash case rules
- Surgery/package/category-specific percentages
- Billing frequency
- Payment timeline
- Reconciliation rules
- Invoice requirements
- Hospital responsibilities
- Other contracting party responsibilities
- Termination
- Termination notice
- Renewal
- Confidentiality
- Indemnity
- Doctor hiring restrictions
- Dispute resolution
- Jurisdiction
- Force majeure
- Annexures
- Share tables

Answer ONLY from the uploaded document.

Do not use general knowledge.

Do not guess.
"""


# ============================================================
# HELPERS
# ============================================================

def clean_json(text: str) -> str:
    text = (text or "").strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\s*```$",
        "",
        text
    )

    return text.strip()


def value(obj, default="Not found in agreement"):
    if isinstance(obj, dict):
        v = obj.get("value", default)

        if v not in (None, ""):
            return v

        return default

    if obj in (None, ""):
        return default

    return obj


def source(obj):
    if isinstance(obj, dict):
        return obj.get("source", "")

    return ""


def fact(label, obj):
    v = value(obj)
    s = source(obj)

    html = f'<div class="fact"><b>{label}:</b> {v}'

    if s:
        html += f'<div class="source">Source: {s}</div>'

    html += "</div>"

    st.markdown(
        html,
        unsafe_allow_html=True
    )


def show_list(items):
    if not items:
        st.info("Not found in agreement")
        return

    for item in items:

        if isinstance(item, dict):

            txt = (
                item.get("value")
                or item.get("text")
                or str(item)
            )

            src = item.get("source", "")

            st.markdown(f"- {txt}")

            if src:
                st.caption(f"Source: {src}")

        else:
            st.markdown(f"- {item}")


# ============================================================
# PDF UPLOAD
# ============================================================

def upload_pdf(uploaded_file):

    client = get_client()

    data = uploaded_file.getvalue()

    if not data:
        raise ValueError("The PDF is empty.")

    fd, temp_path = tempfile.mkstemp(
        suffix=".pdf"
    )

    os.close(fd)

    try:

        Path(temp_path).write_bytes(data)

        remote_file = client.files.upload(
            file=temp_path,
            config=types.UploadFileConfig(
                mime_type="application/pdf",
                display_name=uploaded_file.name,
            ),
        )

        for _ in range(45):

            current = client.files.get(
                name=remote_file.name
            )

            state_obj = getattr(
                current,
                "state",
                None
            )

            state = str(
                getattr(
                    state_obj,
                    "name",
                    state_obj or ""
                )
            ).upper()

            if "FAILED" in state:
                raise RuntimeError(
                    "Gemini could not process this PDF."
                )

            if "ACTIVE" in state or not state:
                return current

            time.sleep(2)

        return client.files.get(
            name=remote_file.name
        )

    finally:

        try:
            os.remove(temp_path)
        except OSError:
            pass


# ============================================================
# ANALYZE AGREEMENT
# ============================================================

def analyze_pdf(uploaded_file):

    client = get_client()

    remote_file = upload_pdf(
        uploaded_file
    )

    response = client.models.generate_content(
        model=GEMINI_MODEL,

        contents=[
            remote_file,
            ANALYSIS_PROMPT
        ],

        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )

    raw = clean_json(
        response.text
    )

    try:

        data = json.loads(raw)

    except json.JSONDecodeError as exc:

        raise ValueError(
            "The AI returned an invalid JSON response. "
            "Please click 'Analyze Agreement' again."
        ) from exc

    return remote_file.name, data


# ============================================================
# ASK QUESTION
# ============================================================

def ask_question(
    file_name,
    question
):

    client = get_client()

    remote_file = client.files.get(
        name=file_name
    )

    prompt = f"""
Answer this question using ONLY the uploaded hospital agreement.

Question:
{question}

Rules:

- Read the complete agreement.
- Read annexures and schedules.
- Read share/deductible tables.
- Do not answer from general knowledge.
- Do not invent a number.
- Do not invent a party name.
- If the actual party name exists in the agreement, use that exact name.
- If the question asks for a calculation based on a percentage stated in
  the agreement, calculate it only when the percentage and required base
  are explicitly available.
- If the question asks about actual patient/revenue/collection data that
  is NOT contained in the agreement, say that the agreement does not
  contain that case data.
- Then explain the applicable agreement rule if one exists.
- Give a direct answer first.
- Then provide:
  Source: [clause/annexure/page]
- If the answer is genuinely absent, say:
  Not found in agreement
- If multiple percentages or cases apply, list them separately.
"""

    response = client.models.generate_content(

        model=GEMINI_MODEL,

        contents=[
            remote_file,
            prompt
        ],

        config=types.GenerateContentConfig(

            system_instruction=(
                "You are a factual hospital agreement "
                "Q&A assistant. "
                "Use only the uploaded PDF. "
                "Never guess. "
                "Do not provide legal advice."
            ),

            temperature=0.0,
        ),
    )

    return (
        response.text or ""
    ).strip()


# ============================================================
# UPLOAD UI
# ============================================================

uploaded = st.file_uploader(
    "📄 Upload Hospital / Medical Service Agreement",
    type=["pdf"],
    help="Upload the complete PDF, including annexures.",
)


if uploaded:

    st.success(
        f"Selected: {uploaded.name}"
    )

    if st.button(
        "🔍 Analyze Agreement",
        type="primary",
        use_container_width=True,
    ):

        with st.spinner(
            "Analyzing the agreement..."
        ):

            try:

                file_name, data = analyze_pdf(
                    uploaded
                )

                st.session_state[
                    "agreement_file_name"
                ] = file_name

                st.session_state[
                    "agreement_data"
                ] = data

                st.session_state[
                    "agreement_name"
                ] = uploaded.name

                st.session_state.pop(
                    "last_answer",
                    None
                )

                st.success(
                    "Analysis complete. "
                    "Facts were extracted from the agreement."
                )

            except Exception as exc:

                st.error(
                    f"Error: {exc}"
                )


# ============================================================
# RESULTS
# ============================================================

data = st.session_state.get(
    "agreement_data"
)


if data:

    basic = (
        data.get(
            "basic_details",
            {}
        )
        or {}
    )

    financial = (
        data.get(
            "financial_reconciliation",
            {}
        )
        or {}
    )


    # ========================================================
    # QUICK SUMMARY
    # ========================================================

    st.markdown(
        "## 📌 Quick Summary"
    )

    cols = st.columns(4)

    cards = [

        (
            "Hospital",
            value(
                basic.get(
                    "hospital_name"
                )
            ),
        ),

        (
            "Other Contracting Party",
            value(
                basic.get(
                    "other_party_name"
                )
            ),
        ),

        (
            "Hospital Share",
            value(
                financial.get(
                    "hospital_share"
                )
            ),
        ),

        (
            "Payment Timeline",
            value(
                financial.get(
                    "payment_timeline"
                )
            ),
        ),

    ]


    for col, (
        label,
        val
    ) in zip(
        cols,
        cards
    ):

        with col:

            st.markdown(
                f"""
                <div class="card">

                    <div class="card-label">
                        {label}
                    </div>

                    <div class="card-value">
                        {val}
                    </div>

                </div>
                """,
                unsafe_allow_html=True,
            )


    # ========================================================
    # FACT SHEET
    # ========================================================

    st.markdown(
        "## 🎯 Fact Sheet"
    )

    c1, c2 = st.columns(2)


    with c1:

        fact(
            "Agreement title",
            basic.get(
                "agreement_title"
            )
        )

        fact(
            "Hospital",
            basic.get(
                "hospital_name"
            )
        )

        fact(
            "Other contracting party",
            basic.get(
                "other_party_name"
            )
        )

        fact(
            "Execution date",
            basic.get(
                "execution_date"
            )
        )

        fact(
            "Effective date",
            basic.get(
                "effective_date"
            )
        )

        fact(
            "Expiry date",
            basic.get(
                "expiry_date"
            )
        )

        fact(
            "Term",
            basic.get(
                "term"
            )
        )


    with c2:

        fact(
            "Hospital share",
            financial.get(
                "hospital_share"
            )
        )

        fact(
            "Other party share",
            financial.get(
                "other_party_share"
            )
        )

        fact(
            "Settlement basis",
            financial.get(
                "settlement_basis"
            )
        )

        fact(
            "Settlement amount definition",
            financial.get(
                "settlement_amount_definition"
            )
        )

        fact(
            "Deductions",
            financial.get(
                "deductions"
            )
        )

        fact(
            "Exclusions",
            financial.get(
                "exclusions"
            )
        )

        fact(
            "TPA / Insurance",
            financial.get(
                "TPA_insurance_rules"
            )
        )


    # ========================================================
    # TABS
    # ========================================================

    tabs = st.tabs(
        [
            "💰 Finance & Recon",
            "📄 Responsibilities",
            "💳 Payment",
            "⚠️ Clauses",
            "🔄 AR/AP Checklist",
            "🧒 Simple Summary",
            "💬 Ask Agreement",
        ]
    )


    # ========================================================
    # FINANCE & RECON
    # ========================================================

    with tabs[0]:

        for label, key in [

            (
                "Hospital share",
                "hospital_share"
            ),

            (
                "Other party share",
                "other_party_share"
            ),

            (
                "Settlement basis",
                "settlement_basis"
            ),

            (
                "Settlement amount definition",
                "settlement_amount_definition"
            ),

            (
                "Deductions",
                "deductions"
            ),

            (
                "Exclusions",
                "exclusions"
            ),

            (
                "TPA / Insurance rules",
                "TPA_insurance_rules"
            ),

            (
                "Cash case rules",
                "cash_case_rules"
            ),

            (
                "Billing frequency",
                "billing_frequency"
            ),

            (
                "Payment timeline",
                "payment_timeline"
            ),

            (
                "Reconciliation rules",
                "reconciliation_rules"
            ),

        ]:

            fact(
                label,
                financial.get(key)
            )


    # ========================================================
    # RESPONSIBILITIES
    # ========================================================

    with tabs[1]:

        st.subheader(
            "🏥 Hospital responsibilities"
        )

        show_list(
            data.get(
                "hospital_responsibilities",
                []
            )
        )

        st.subheader(
            "🤝 Other contracting party responsibilities"
        )

        show_list(
            data.get(
                "second_party_responsibilities",
                []
            )
        )


    # ========================================================
    # PAYMENT
    # ========================================================

    with tabs[2]:

        show_list(
            data.get(
                "payment_and_invoicing",
                []
            )
        )


    # ========================================================
    # CLAUSES
    # ========================================================

    with tabs[3]:

        clauses = (
            data.get(
                "important_clauses",
                {}
            )
            or {}
        )

        for label, key in [

            (
                "Termination",
                "termination"
            ),

            (
                "Termination notice",
                "termination_notice"
            ),

            (
                "Renewal",
                "renewal"
            ),

            (
                "Confidentiality",
                "confidentiality"
            ),

            (
                "Indemnity",
                "indemnity"
            ),

            (
                "Dispute resolution",
                "dispute_resolution"
            ),

            (
                "Jurisdiction",
                "jurisdiction"
            ),

            (
                "Doctor hiring restriction",
                "doctor_hiring_restriction"
            ),

            (
                "Force majeure",
                "force_majeure"
            ),

        ]:

            fact(
                label,
                clauses.get(key)
            )


    # ========================================================
    # AR/AP CHECKLIST
    # ========================================================

    with tabs[4]:

        st.info(
            "Use this checklist when matching hospital data "
            "against the company/central reconciliation sheet."
        )

        show_list(
            data.get(
                "reconciliation_summary",
                []
            )
        )

        if data.get(
            "points_to_check"
        ):

            st.subheader(
                "🔎 Points to check"
            )

            show_list(
                data.get(
                    "points_to_check",
                    []
                )
            )


    # ========================================================
    # SIMPLE SUMMARY
    # ========================================================

    with tabs[5]:

        st.write(
            data.get(
                "simple_summary"
            )
            or
            "Not found in agreement"
        )


    # ========================================================
    # ASK AGREEMENT
    # ========================================================

    with tabs[6]:

        st.subheader(
            "💬 Ask the Agreement"
        )

        st.caption(
            "Examples: What is the hospital share? "
            "What is the payment timeline? "
            "What amount is the 30% applied to?"
        )

        question = st.text_input(
            "Your question",
            placeholder="What is the hospital share?",
            key="agreement_question",
        )


        if st.button(
            "Ask",
            type="primary",
            key="ask_button",
        ):

            if not question.strip():

                st.warning(
                    "Please enter a question."
                )

            else:

                with st.spinner(
                    "Finding the exact answer in the agreement..."
                ):

                    try:

                        st.session_state[
                            "last_answer"
                        ] = ask_question(

                            st.session_state[
                                "agreement_file_name"
                            ],

                            question.strip(),
                        )

                    except Exception as exc:

                        st.session_state[
                            "last_answer"
                        ] = f"Error: {exc}"


        if st.session_state.get(
            "last_answer"
        ):

            st.markdown(
                "### Answer"
            )

            st.info(
                st.session_state[
                    "last_answer"
                ]
            )


    # ========================================================
    # FOOTER
    # ========================================================

    st.caption(
        "This tool provides document-understanding and operational "
        "support, not legal advice. Verify critical terms against "
        "the signed agreement."
    )


else:

    st.markdown(
        "### 👋 Start here"
    )

    st.info(
        "Upload the complete agreement PDF above, "
        "then click **Analyze Agreement**."
    )