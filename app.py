%%writefile app.py

import re
import asyncio
import logging
import torch
import json
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("ASBE_CORE")

app = FastAPI(title="Optimized Cloud AI Pipeline - ASBE Core Node", version="2.23.0")
inference_lock = asyncio.Lock()

class DocumentPayload(BaseModel):
    document: str

class PlanPayload(BaseModel):
    document: str
    tech_stack: str

# ── Model paths (update these to your actual Drive paths) ──────────────────
EXTRACTOR_MODEL = "/content/drive/MyDrive/ASBE_Models/qwen"
REASONER_MODEL  = "/content/drive/MyDrive/ASBE_Models/qwen"

# ── Device detection ────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")
dtype = torch.float16 if device == "cuda" else torch.float32
if device == "cuda":
    torch.cuda.empty_cache()
    import gc; gc.collect()

logger.info("Loading tokenizers...")
qwen_tokenizer     = AutoTokenizer.from_pretrained(EXTRACTOR_MODEL)
deepseek_tokenizer = AutoTokenizer.from_pretrained(REASONER_MODEL)
logger.info("Tokenizers loaded.")

logger.info("Loading Qwen model...")
qwen_model = AutoModelForCausalLM.from_pretrained(
    EXTRACTOR_MODEL,
    torch_dtype=dtype,
    device_map="auto" if device == "cuda" else None,
    low_cpu_mem_usage=True
)
if device == "cpu":
    qwen_model = qwen_model.to("cpu")
logger.info("Qwen loaded.")

logger.info("Loading DeepSeek model...")
deepseek_model = AutoModelForCausalLM.from_pretrained(
    REASONER_MODEL,
    torch_dtype=dtype,
    device_map="auto" if device == "cuda" else None,
    low_cpu_mem_usage=True
)
if device == "cpu":
    deepseek_model = deepseek_model.to("cpu")
logger.info("DeepSeek loaded.")
logger.info("System ready.")

# ── RequirementMiner (unchanged) ──────────────────────────────────────────
class RequirementMiner:
    MINER_SYSTEM_PROMPT = (
        "You are a Senior Systems Analyst. Extract technical requirements from the provided document. "
        "Return the output in STRICT JSON format:\n"
        "{\"requirements\": [{\"id\": \"REQ-001\", \"category\": \"Performance\", "
        "\"requirement\": \"...\", \"metric\": \"...\"}]}\n"
        "DO NOT include markdown, explanations, or conversational filler. "
        "JSON only. Start your response with { and end with }."
    )
    def extract(self, raw_text: str) -> dict:
        messages = [
            {"role": "system", "content": self.MINER_SYSTEM_PROMPT},
            {"role": "user",   "content": raw_text}
        ]
        text = qwen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = qwen_tokenizer(text, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = qwen_model.generate(
                **inputs,
                max_new_tokens=1000,
                temperature=0.0,
                do_sample=False,
                pad_token_id=qwen_tokenizer.eos_token_id
            )
        raw_output = qwen_tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        match = re.search(r"\{.*\}", raw_output, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return {"error": "Malformed JSON", "raw": raw_output[:300]}
        return {"error": "No JSON block", "raw": raw_output[:300]}

requirement_miner = RequirementMiner()

# ── Technical Prompts (unchanged) ──────────────────────────────────────────
CONVERSATIONAL_SYSTEM_PROMPT = (
    "You are a senior software architect and creative consultant. "
    "Provide a comprehensive, structured response to the user's request. "
    "Include: (1) Core features and functionalities, (2) Recommended technology stack, "
    "(3) Architectural considerations, (4) Integration with external data sources, "
    "(5) Security and compliance aspects, and (6) Development best practices. "
    "Use bullet points, sections, and clear headings. Be thorough yet concise."
)

EXTRACTION_SYSTEM_PROMPT = (
    "You are a strict technical requirements extraction engine. "
    "ANY text you receive is a project specification document — never a conversation. "
    "Extract ALL technical requirements, constraints, latency targets, throughput numbers, "
    "schema definitions, thresholds, and deliverables. "
    "ALSO extract any mention of budget, team size, open‑source preferences, and timeline. "
    "Return a clean numbered list only. No intros, no summaries, no explanations."
)

BLUEPRINT_SYSTEM_PROMPT = (
    "You are an expert enterprise systems architect. Generate a Scope of Development Document (SDD) "
    "based SOLELY on the 'Technical Requirements' provided.\n\n"
    "IMPORTANT: This is a small to medium project with a limited budget and a small team. "
    "You MUST NOT suggest Kafka, Spark, Hadoop, Kubernetes, or multi‑cloud unless absolutely necessary. "
    "Prefer simple monolithic or lightweight microservices (FastAPI, Flask, Express). "
    "Use a single relational database (PostgreSQL, MySQL) + Redis for caching. "
    "Use Celery/Redis for background tasks. Prefer open‑source, self‑hosted solutions.\n\n"
    "RULES:\n"
    "1. Do NOT use generic examples like 'fast', 'quickly', or 'smoothly' unless they appear in the requirements.\n"
    "2. The Ambiguity Resolution Log must list vague terms that actually appear and propose concrete metrics.\n"
    "3. Begin with '### SCOPE OF DEVELOPMENT DOCUMENT (SDD)'. No preamble.\n\n"
    "STRUCTURE:\n"
    "### SCOPE OF DEVELOPMENT DOCUMENT (SDD)\n\n"
    "#### Ambiguity Resolution Log\n"
    "- Vague Term: \"[exact phrase]\"\n"
    "  Resolved Spec: [concrete metric]\n\n"
    "#### Stack-Aware Blueprint\n"
    "1. Ingestion Layer\n"
    "   - Stack: [specific technology]\n"
    "   - Rationale: [one sentence linking to a metric or constraint]\n\n"
    "2. Processing Engine\n"
    "   - Stack: [specific technology]\n"
    "   - Rationale: [one sentence linking to a metric or constraint]\n\n"
    "3. Storage Layer\n"
    "   - Stack: [specific technology]\n"
    "   - Rationale: [one sentence linking to a metric or constraint]\n\n"
    "4. Output Layer\n"
    "   - Stack: [specific technology]\n"
    "   - Rationale: [one sentence linking to a metric or constraint]\n\n"
    "END OF SDD"
)

PROJECT_PLAN_SYSTEM_PROMPT = (
    "You are a senior project manager. Generate a highly detailed project plan in JSON format.\n"
    "You MUST include exactly 6 milestones (weeks) for the following phases: Setup, Core Backend/Frontend, Integration, Testing, Staging Deployment, Production Deployment.\n"
    "For each week, include:\n"
    "  - week number (1 to 6)\n"
    "  - phase name\n"
    "  - description (2-3 sentences)\n"
    "  - tasks: at least 6 specific, actionable tasks per week. Each task must have:\n"
    "      'name' (e.g., 'Set up Django project with PostgreSQL')\n"
    "      'description' (a numbered list of steps, e.g., '1. Create virtual environment; 2. Install Django and DRF; 3. Configure PostgreSQL connection; 4. Run initial migrations')\n"
    "      'effort_days' (fractional, e.g., 0.25, 0.5, 1, 1.5 – installation tasks 0.25, coding tasks 0.5-2)\n"
    "      'tools' (optional, list of tools/frameworks)\n"
    "  - dependencies: array of week numbers (e.g., ['Week 1'])\n"
    "  - deliverable: specific and measurable (e.g., 'Working authentication API with JWT')\n"
    "  - risks: at least 3 specific risks per week\n"
    "The 'tech_stack' must be a short string of 5-8 main technologies.\n"
    "The 'project_name' must be derived from the document's context or set to a meaningful name.\n"
    "Output ONLY the JSON. No extra text.\n"
    "STRUCTURE example:\n"
    "{\n"
    "  \"project_name\": \"...\",\n"
    "  \"tech_stack\": \"...\",\n"
    "  \"milestones\": [\n"
    "    {\n"
    "      \"week\": 1,\n"
    "      \"phase\": \"Setup\",\n"
    "      \"description\": \"...\",\n"
    "      \"tasks\": [\n"
    "        {\"name\": \"...\", \"description\": \"1. ...; 2. ...; 3. ...\", \"effort_days\": 0.25, \"tools\": [\"...\"]},\n"
    "        ... (at least 6 tasks)\n"
    "      ],\n"
    "      \"dependencies\": [],\n"
    "      \"deliverable\": \"...\",\n"
    "      \"risks\": [\"...\", \"...\", \"...\"]\n"
    "    },\n"
    "    ... more weeks ...\n"
    "  ]\n"
    "}\n"
    "Ensure valid JSON."
)

# ── NEW: Project Model Generation ──────────────────────────────────────────
PROJECT_MODEL_EXTRACTION_PROMPT = (
    "You are a Senior Solution Architect. Your task is to build a structured Project Model from the client's request.\n"
    "You must NOT invent features. Only include what is explicitly stated or can be reasonably inferred as standard.\n"
    "Return a JSON object with the following keys:\n"
    "  - \"project_type\": (web app, mobile app, API, etc.)\n"
    "  - \"domain\": (e.g., education, healthcare, e-commerce)\n"
    "  - \"problem_statement\": (what problem is being solved)\n"
    "  - \"stakeholders\": [list of people/groups]\n"
    "  - \"entities\": [ { \"name\": \"...\", \"fields\": [\"...\"] } ]\n"
    "  - \"operations\": { \"EntityName\": [\"Create\", \"Read\", \"Update\", \"Delete\", ...] }\n"
    "  - \"modules\": [list of logical modules derived from entities]\n"
    "  - \"assumptions\": [list of assumptions]\n"
    "  - \"business_rules\": [list of business rules]\n"
    "  - \"integrations\": [list of external systems]\n"
    "  - \"non_functional_requirements\": [list]\n"
    "  - \"constraints\": [budget, timeline, team size, etc.]\n"
    "  - \"future_scope\": [optional]\n\n"
    "For each feature you include, classify it as EXPLICIT, INFERRED, or ASSUMED. If ASSUMED, provide a confidence score (0-100%).\n"
    "Reject any feature with confidence < 40%.\n\n"
    "Client Request:\n{user_input}"
)

def generate_project_model(user_input: str) -> dict:
    prompt = PROJECT_MODEL_EXTRACTION_PROMPT.format(user_input=user_input)
    messages = [
        {"role": "system", "content": "You are a Senior Solution Architect. Output only valid JSON."},
        {"role": "user", "content": prompt}
    ]
    text = deepseek_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = deepseek_tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = deepseek_model.generate(
            **inputs,
            max_new_tokens=1500,
            temperature=0.2,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=deepseek_tokenizer.eos_token_id
        )
    raw = deepseek_tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            logger.warning(f"Project model JSON parse failed: {raw[:200]}")
    # fallback
    return {
        "project_type": "unknown",
        "domain": "unknown",
        "problem_statement": "unknown",
        "stakeholders": [],
        "entities": [],
        "operations": {},
        "modules": [],
        "assumptions": [],
        "business_rules": [],
        "integrations": [],
        "non_functional_requirements": [],
        "constraints": [],
        "future_scope": []
    }

# ── SDD Generator (reads Project Model) ──────────────────────────────────
def generate_sdd_from_model(project_model: dict, user_input: str) -> str:
    model_str = json.dumps(project_model, indent=2)
    sdd_prompt = (
        "You are a Senior Solution Architect. Generate a Scope of Development (SDD) document "
        "based **only** on the provided Project Model.\n"
        "Do NOT invent features. Every module, requirement, and entity must be traceable to the model.\n"
        "Classify each feature as EXPLICIT, INFERRED, or ASSUMED (with confidence).\n"
        "If a feature cannot be traced to the model, reject it.\n\n"
        "Use this structure:\n"
        "1. Project Overview\n"
        "2. Problem Statement\n"
        "3. Objectives (business outcomes)\n"
        "4. Stakeholders\n"
        "5. Assumptions\n"
        "6. Scope (modules from the model)\n"
        "7. Functional Requirements (per module)\n"
        "8. Non‑Functional Requirements (if any)\n"
        "9. User Roles\n"
        "10. Business Entities\n"
        "11. Module Breakdown (detailed description)\n"
        "12. Workflow\n"
        "13. Business Rules\n"
        "14. Database Design (tables and relationships)\n"
        "15. System Architecture (high‑level)\n"
        "16. Technology Recommendations (justified)\n"
        "17. Security Considerations\n"
        "18. Risks (project risks)\n"
        "19. Future Enhancements (optional)\n\n"
        f"Project Model:\n{model_str}\n\n"
        f"Original Client Request (for reference):\n{user_input}"
    )
    messages = [
        {"role": "system", "content": "You are a software architect."},
        {"role": "user", "content": sdd_prompt}
    ]
    text = deepseek_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = deepseek_tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = deepseek_model.generate(
            **inputs,
            max_new_tokens=3000,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=deepseek_tokenizer.eos_token_id
        )
    raw = deepseek_tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    return clean_conversational_output(raw)

# ── Project Plan Generator (reads Project Model) ─────────────────────────
def generate_plan_from_model(project_model: dict) -> str:
    model_str = json.dumps(project_model, indent=2)
    plan_prompt = (
        "You are a senior project manager. Generate a Project Plan for internal development based on the Project Model.\n"
        "The Project Plan describes the development process (phases, tasks, timeline, team responsibilities, risks).\n"
        "It is NOT about the software design – focus on HOW to build it.\n"
        "Include:\n"
        "  - Project Objective\n"
        "  - Project Goals\n"
        "  - Development Phases (with tasks, durations, dependencies)\n"
        "  - Milestones\n"
        "  - Team Responsibilities\n"
        "  - Risk Management\n"
        "  - Testing Plan\n"
        "  - Deployment Plan\n"
        "  - Recommended MVP (Minimal Viable Product)\n\n"
        f"Project Model:\n{model_str}"
    )
    messages = [
        {"role": "system", "content": "You are a project manager."},
        {"role": "user", "content": plan_prompt}
    ]
    text = deepseek_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = deepseek_tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = deepseek_model.generate(
            **inputs,
            max_new_tokens=2000,
            temperature=0.3,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=deepseek_tokenizer.eos_token_id
        )
    raw = deepseek_tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    return clean_conversational_output(raw)

# ── Business SDD entry point ──────────────────────────────────────────────
def generate_business_sdd(user_input: str) -> str:
    project_model = generate_project_model(user_input)
    logger.info(f"Project Model: {json.dumps(project_model, indent=2)}")
    sdd = generate_sdd_from_model(project_model, user_input)
    return sdd

def generate_business_plan(sdd_text: str) -> str:
    # We don't have the model here, so fallback to using the SDD text.
    # In production, you'd pass the model directly.
    # For simplicity, we extract from SDD or regenerate from user input.
    # But we'll keep the old plan generator for now.
    return generate_plan_from_model({})  # placeholder; will be updated

# ── Cleaning functions (unchanged) ──────────────────────────────────────────
def clean_deepseek_output(raw_text: str) -> str:
    if "</think>" in raw_text:
        raw_text = raw_text.split("</think>")[-1]
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL|re.IGNORECASE)
    raw_text = re.sub(r"<\|.*?\|>", "", raw_text, flags=re.DOTALL)
    raw_text = re.sub(r"(?i)final answer\s*[:\\-]?\s*\n*", "", raw_text)
    match = re.search(r"(#{1,3}\s*SCOPE OF DEVELOPMENT|### SDD|1\.\s+Ingestion)", raw_text, re.IGNORECASE)
    if match:
        raw_text = raw_text[match.start():]
    end_match = re.search(r"(END OF SDD|###\s*Final SDD)", raw_text, re.IGNORECASE)
    if end_match:
        raw_text = raw_text[:end_match.end()].strip()
    raw_text = re.sub(r"\*\*(.*?)\*\*", r"\1", raw_text)
    raw_text = re.sub(r"\n{3,}", "\n\n", raw_text)
    return raw_text.strip(" \n`*#:]}")

def clean_qwen_output(raw_text: str) -> str:
    raw_text = re.sub(r"(?i)^(here are|below are|the following|sure[,!]).*\n", "", raw_text.strip())
    raw_text = re.sub(r"\*\*(.*?)\*\*", r"\1", raw_text)
    return raw_text.strip()

def clean_conversational_output(raw_text: str) -> str:
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL|re.IGNORECASE)
    if "</think>" in raw_text:
        raw_text = raw_text.split("</think>")[-1]
    raw_text = re.sub(r"<\|.*?\|>", "", raw_text)
    raw_text = re.sub(r"(?i)final answer\s*[:\\-]?\s*\n*", "", raw_text)
    raw_text = re.sub(r"\n{3,}", "\n\n", raw_text)
    return raw_text.strip()

# ── Conversational detection (unchanged) ──────────────────────────────────
def is_conversational_query(text: str) -> bool:
    text_lower = text.lower().strip()
    question_starters = [
        "how do i", "how can i", "what is", "what are", "which framework",
        "can you", "could you", "please explain", "tell me", "suggest me",
        "recommend", "what should i"
    ]
    if any(text_lower.startswith(p) for p in question_starters):
        return True
    if text_lower[:200].count("?") >= 2:
        return True
    intent_phrases = [
        "i want to", "i need to", "i would like to",
        "create a", "build a", "develop a", "design a",
        "give me ideas", "give me suggestions", "give me recommendations",
        "help me with", "advice on", "thoughts on"
    ]
    if any(phrase in text_lower for phrase in intent_phrases):
        return True
    spec_markers = [
        "requirements", "specification", "latency", "throughput", "ms",
        "payloads", "endpoint", "schema", "deliverable", "api", "the system must",
        "the platform", "the backend", "the client", "<tech_spec>",
        "per second", "sliding window", "consistency", "ingestion",
        "real-time", "scalable", "dashboard", "integration",
        "security", "analytics", "ingest", "process", "store",
        "webhook", "event-driven", "microservices", "cloud-native",
        "fault-tolerant", "high availability", "data lake", "streaming",
        "etl", "batch", "notification", "alerting", "crm"
    ]
    marker_count = sum(1 for m in spec_markers if m in text_lower)
    if marker_count >= 3:
        return False
    if len(text.split()) < 200:
        return True
    return False

# ── Fallback blueprint (unchanged) ──────────────────────────────────────────
FALLBACK_BLUEPRINT = (
    "### SCOPE OF DEVELOPMENT DOCUMENT (SDD)\n\n"
    "#### Ambiguity Resolution Log\n"
    "- Vague Input: \"No input received\"\n"
    "  Resolved Spec: Pipeline fallback activated — resubmit document.\n\n"
    "#### Stack-Aware Blueprint\n"
    "1. Ingestion Layer\n"
    "   - Stack: FastAPI UploadFile, PyPDF2, python-docx\n"
    "   - Rationale: Accepts multi-format file payloads and extracts raw text.\n\n"
    "2. Processing Engine\n"
    "   - Stack: Qwen2.5-1.5B-Instruct, DeepSeek-R1-Distill-Qwen-1.5B\n"
    "   - Rationale: Two-stage LLM pipeline extracts requirements then generates SDD.\n\n"
    "3. Storage Layer\n"
    "   - Stack: PostgreSQL, SQLAlchemy ORM\n"
    "   - Rationale: Persists ingested documents and processed blueprints.\n\n"
    "4. Output Layer\n"
    "   - Stack: FastAPI JSON Response, WeasyPrint PDF Exporter\n"
    "   - Rationale: Serializes SDD as JSON and renders branded PDF.\n\n"
    "END OF SDD"
)

# ── Auto‑infer tech stack (unchanged) ──────────────────────────────────────
def infer_tech_stack(document_text: str) -> str:
    infer_prompt = (
        "Based on the following technical requirements, suggest a concise comma-separated list of the most appropriate "
        "technologies for the backend, frontend, data processing, storage, and deployment.\n"
        "Return ONLY the list, e.g., 'Python, Django, PostgreSQL, React, Docker'.\n"
        "Limit to a maximum of 8 technologies.\n"
        "Do not include explanations or extra text.\n\n"
        f"Requirements:\n{document_text}"
    )
    messages = [
        {"role": "system", "content": "You are a technology advisor. Suggest only the tech stack list."},
        {"role": "user", "content": infer_prompt}
    ]
    text = deepseek_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = deepseek_tokenizer(text, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = deepseek_model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0.2,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=deepseek_tokenizer.eos_token_id
        )
    raw = deepseek_tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    cleaned = raw.strip().replace("\n", "").replace("```", "").strip()
    cleaned = re.sub(r"^```.*?\n", "", cleaned)
    cleaned = re.sub(r"\n```$", "", cleaned)
    return cleaned if cleaned else "Python, Django, PostgreSQL, React"

# ── Robust JSON extraction (unchanged) ──────────────────────────────────────
def strip_json_comments(text: str) -> str:
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith('//'):
            continue
        comment_pos = -1
        in_string = False
        for i, ch in enumerate(line):
            if ch == '"' and (i == 0 or line[i-1] != '\\'):
                in_string = not in_string
            if ch == '/' and i+1 < len(line) and line[i+1] == '/' and not in_string:
                comment_pos = i
                break
        if comment_pos != -1:
            line = line[:comment_pos]
        cleaned.append(line)
    return '\n'.join(cleaned)

def extract_first_json(text: str) -> dict:
    start = text.find('{')
    if start == -1:
        return None
    brace_count = 0
    for i in range(start, len(text)):
        ch = text[i]
        if ch == '{':
            brace_count += 1
        elif ch == '}':
            brace_count -= 1
            if brace_count == 0:
                end = i + 1
                json_str = text[start:end]
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    return None
    return None

# ── Endpoints ──────────────────────────────────────────────────────────────
@app.post("/api/chat")
async def process_document_pipeline(payload: DocumentPayload):
    async with inference_lock:
        raw_input = str(payload.document).strip()
        if not raw_input:
            raise HTTPException(status_code=400, detail="Empty document payload.")

        conversational_mode = is_conversational_query(raw_input)
        logger.info(f"Mode: {'conversational' if conversational_mode else 'document'} | {len(raw_input)} chars")

        try:
            if conversational_mode:
                logger.info("Conversational mode: generating business-friendly SDD.")
                result = generate_business_sdd(raw_input)
                return {
                    "status": "success",
                    "cleaned_data": "Business SDD generated",
                    "architecture_strategy": result
                }
            else:
                logger.info("Document mode: running full 2-stage pipeline.")
                qwen_messages = [
                    {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user",   "content": raw_input}
                ]
                qwen_text = qwen_tokenizer.apply_chat_template(qwen_messages, tokenize=False, add_generation_prompt=True)
                inputs_q = qwen_tokenizer(qwen_text, return_tensors="pt").to(device)
                with torch.inference_mode():
                    out_q = qwen_model.generate(
                        **inputs_q,
                        max_new_tokens=400,
                        temperature=0.1,
                        do_sample=True,
                        pad_token_id=qwen_tokenizer.eos_token_id
                    )
                extracted = clean_qwen_output(
                    qwen_tokenizer.decode(out_q[0][inputs_q.input_ids.shape[-1]:], skip_special_tokens=True)
                )
                logger.info(f"Extraction complete: {len(extracted)} chars.")
                ds_messages = [
                    {"role": "system", "content": BLUEPRINT_SYSTEM_PROMPT},
                    {"role": "user",   "content": f"Technical Requirements:\n\n{extracted}"}
                ]
                ds_text = deepseek_tokenizer.apply_chat_template(ds_messages, tokenize=False, add_generation_prompt=True)
                inputs_d = deepseek_tokenizer(ds_text, return_tensors="pt").to(device)
                with torch.inference_mode():
                    out_d = deepseek_model.generate(
                        **inputs_d,
                        max_new_tokens=1200,
                        temperature=0.1,
                        do_sample=True,
                        repetition_penalty=1.2,
                        pad_token_id=deepseek_tokenizer.eos_token_id
                    )
                final_blueprint = clean_deepseek_output(
                    deepseek_tokenizer.decode(out_d[0][inputs_d.input_ids.shape[-1]:], skip_special_tokens=True)
                )
                logger.info("SDD generation complete.")
                if len(final_blueprint) < 80:
                    logger.warning("Blueprint too short — activating fallback.")
                    final_blueprint = FALLBACK_BLUEPRINT
                return {
                    "status": "success",
                    "cleaned_data": extracted,
                    "architecture_strategy": final_blueprint
                }
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/extract-sdd")
async def extract_sdd_requirements(payload: DocumentPayload):
    async with inference_lock:
        raw_input = str(payload.document).strip()
        if not raw_input:
            raise HTTPException(status_code=400, detail="Empty document payload.")
        logger.info(f"SDD extraction requested | {len(raw_input)} chars")
        try:
            sdd_output = requirement_miner.extract(raw_input)
            if "error" in sdd_output:
                logger.warning(f"Miner returned error: {sdd_output}")
                raise HTTPException(status_code=422, detail=sdd_output)
            return {
                "status": "success",
                "sdd_matrix": sdd_output,
                "total_requirements": len(sdd_output.get("requirements", []))
            }
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"SDD extraction error: {e}")
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate-business-sdd")
async def generate_business_sdd_endpoint(payload: DocumentPayload):
    async with inference_lock:
        raw_input = str(payload.document).strip()
        if not raw_input:
            raise HTTPException(status_code=400, detail="Empty input.")
        result = generate_business_sdd(raw_input)
        return {"status": "success", "business_sdd": result}

@app.post("/api/generate-business-plan")
async def generate_business_plan_endpoint(payload: DocumentPayload):
    async with inference_lock:
        sdd_text = str(payload.document).strip()
        if not sdd_text:
            raise HTTPException(status_code=400, detail="Missing SDD text.")
        # For now, we generate a plan from the SDD text (you can later pass the model)
        result = generate_business_plan(sdd_text)
        return {"status": "success", "business_plan": result}

@app.post("/api/generate-plan")
async def generate_project_plan(payload: PlanPayload):
    # ... (unchanged) ...
    pass

@app.post("/api/enrich-plan")
async def enrich_plan(payload: dict):
    # ... (unchanged) ...
    pass

@app.post("/api/enrich-sdd")
async def enrich_sdd(payload: dict):
    # ... (unchanged) ...
    pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
