import os
import re
import time
import json
import requests
import uvicorn
from io import BytesIO
from typing import TypedDict
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from docx import Document
from pypdf import PdfReader
from langgraph.graph import StateGraph, END

# ── PDF generation imports ──────────────────────────────────────────────
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.pdfgen import canvas

# =========================================================
# FASTAPI INITIALIZATION
# =========================================================
app = FastAPI(title="ASBE Document Extraction Processing Node", version="2.17.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Update this to your current ngrok URL from Colab ─────────
COLAB_CORE_TUNNEL_URL = "https://sustainer-reporter-animation.ngrok-free.dev"  # <--- CHANGE ME

TUNNEL_HEADERS = {
    "Bypass-Tunnel-Reminder": "true",
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
    "Content-Type": "application/json"
}

# =========================================================
# LANGGRAPH STATE & WORKFLOW (unchanged)
# =========================================================
class GraphState(TypedDict):
    raw_payload: str
    extracted_requirements: str
    ambiguity_matrix: str
    technical_architecture_blueprint: str

def call_cloud_with_bust(endpoint: str, payload_text: str, timeout: int = 180) -> dict:
    base_url = COLAB_CORE_TUNNEL_URL.rstrip('/')
    bust_url = f"{base_url}/{endpoint.lstrip('/')}?_t={int(time.time()*1000)}"
    headers = {
        "Content-Type": "application/json",
        "Cache-Control": "no-cache, no-store, must-revalidate",
        "Pragma": "no-cache",
        "Expires": "0",
        "Bypass-Tunnel-Reminder": "true"
    }
    try:
        resp = requests.post(bust_url, json={"document": payload_text}, headers=headers, timeout=timeout)
        if resp.status_code == 200:
            return resp.json()
        return {"error": f"HTTP {resp.status_code}: {resp.text[:200]}"}
    except Exception as e:
        return {"error": str(e)}

def extract_requirements_node(state: GraphState) -> GraphState:
    print("[NODE 1] Extracting requirements...")
    data = call_cloud_with_bust("/api/extract-sdd", state["raw_payload"])
    if "error" in data:
        print(f"[NODE 1] SDD extraction failed, falling back to /api/chat")
        fallback = call_cloud_with_bust("/api/chat", state["raw_payload"])
        state["extracted_requirements"] = fallback.get("cleaned_data", "Extraction failed.")
    else:
        sdd_matrix = data.get("sdd_matrix", {})
        reqs = sdd_matrix.get("requirements", [])
        lines = []
        for r in reqs:
            lines.append(f"[{r.get('id','REQ')}] ({r.get('category','Tech')}): {r.get('requirement','')} | Metric: {r.get('metric','N/A')}")
        state["extracted_requirements"] = "\n".join(lines) if lines else "No structured requirements found."
    print(f"[NODE 1] Extracted {len(state['extracted_requirements'])} chars")
    return state

def generate_sdd_blueprint_node(state: GraphState) -> GraphState:
    print("[NODE 2] Generating fresh SDD blueprint...")
    force_fresh_prompt = (
        "IGNORE ANY PREVIOUS CONVERSATION. START FRESH.\n"
        "Generate a brand new Scope of Development Document (SDD) based ONLY on the requirements below.\n"
        "Do NOT repeat any prior output.\n\n"
        f"REQUIREMENTS:\n{state['extracted_requirements']}"
    )
    data = call_cloud_with_bust("/api/chat", force_fresh_prompt)
    if "error" in data:
        state["technical_architecture_blueprint"] = f"Blueprint failed: {data['error']}"
        state["ambiguity_matrix"] = "N/A"
        return state

    full_sdd = data.get("architecture_strategy", "")
    amb_match = re.search(r"#### Ambiguity Resolution Log(.*?)#### Stack-Aware Blueprint", full_sdd, re.DOTALL|re.IGNORECASE)
    state["ambiguity_matrix"] = amb_match.group(1).strip() if amb_match else "No ambiguity section."
    state["technical_architecture_blueprint"] = full_sdd
    print("[NODE 2] Blueprint generated successfully")
    return state

workflow = StateGraph(GraphState)
workflow.add_node("extract_reqs", extract_requirements_node)
workflow.add_node("generate_blueprint", generate_sdd_blueprint_node)
workflow.set_entry_point("extract_reqs")
workflow.add_edge("extract_reqs", "generate_blueprint")
workflow.add_edge("generate_blueprint", END)
compiled_graph = workflow.compile()

# =========================================================
# FILE PARSING HELPERS
# =========================================================
def robust_format(text: str) -> str:
    if not text:
        return ""
    return "\n".join(line.strip() for line in text.replace("\\n", "\n").split("\n"))

def extract_text_from_file(bytes_data: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".txt"):
        return bytes_data.decode("utf-8", errors="ignore")
    elif name.endswith(".docx"):
        return "\n".join(p.text for p in Document(BytesIO(bytes_data)).paragraphs)
    elif name.endswith(".pdf"):
        reader = PdfReader(BytesIO(bytes_data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise HTTPException(400, "Unsupported file type")

# =========================================================
# PDF GENERATOR — Uses expanded_tasks if available
# =========================================================
def header_footer(canvas_obj, doc):
    canvas_obj.saveState()
    canvas_obj.setFont('Helvetica-Bold', 12)
    canvas_obj.setFillColor(colors.darkblue)
    canvas_obj.drawString(2*cm, A4[1] - 1.5*cm, "PROJEXINO")
    canvas_obj.setFont('Helvetica', 9)
    canvas_obj.setFillColor(colors.grey)
    canvas_obj.drawString(2*cm, A4[1] - 2*cm, "Intelligent Project Planning")
    canvas_obj.setStrokeColor(colors.darkblue)
    canvas_obj.line(2*cm, A4[1] - 2.2*cm, A4[0] - 2*cm, A4[1] - 2.2*cm)
    canvas_obj.setFont('Helvetica', 8)
    canvas_obj.setFillColor(colors.black)
    page_num = canvas_obj.getPageNumber()
    canvas_obj.drawRightString(A4[0] - 2*cm, 1.5*cm, f"Page {page_num}")
    canvas_obj.restoreState()

def generate_plan_pdf(plan: dict) -> bytes:
    # Default overview fields if missing
    if "project_overview" not in plan:
        plan["project_overview"] = (
            "This project plan outlines the complete development lifecycle with detailed "
            "weekly milestones, task breakdowns, effort estimates, and risk mitigation strategies."
        )
    if "assumptions" not in plan:
        plan["assumptions"] = (
            "The development team has access to required tools and infrastructure. "
            "Third-party APIs are available and properly configured. "
            "All team members are available for the full duration of the project."
        )
    if "constraints" not in plan:
        plan["constraints"] = (
            "The project must be delivered within the specified 6-week timeline. "
            "Budget and team size are fixed. Open-source tools are preferred."
        )

    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=2.2*cm,
        rightMargin=2.2*cm,
        topMargin=3.5*cm,
        bottomMargin=2.5*cm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'TitleStyle', parent=styles['Heading1'],
        fontSize=22, spaceAfter=8, spaceBefore=4,
        alignment=TA_CENTER, textColor=colors.darkblue
    )
    section_style = ParagraphStyle(
        'SectionStyle', parent=styles['Heading2'],
        fontSize=15, spaceAfter=6, spaceBefore=10,
        textColor=colors.darkblue
    )
    week_style = ParagraphStyle(
        'WeekStyle', parent=styles['Heading2'],
        fontSize=13, spaceAfter=4, spaceBefore=8,
        textColor=colors.white,
        backColor=colors.darkblue,
        borderPad=6
    )
    subheading_style = ParagraphStyle(
        'SubheadingStyle', parent=styles['Heading3'],
        fontSize=11, spaceAfter=3, spaceBefore=6,
        textColor=colors.HexColor('#1a3a5c')
    )
    body_style = ParagraphStyle(
        'BodyStyle', parent=styles['Normal'],
        fontSize=10, leading=15, spaceAfter=4,
        alignment=TA_JUSTIFY
    )
    label_style = ParagraphStyle(
        'LabelStyle', parent=styles['Normal'],
        fontSize=10, leading=14, spaceAfter=3,
        textColor=colors.darkblue
    )
    risk_style = ParagraphStyle(
        'RiskStyle', parent=styles['Normal'],
        fontSize=9, leading=13, spaceAfter=2,
        leftIndent=15, textColor=colors.HexColor('#8B0000')
    )
    table_header_style = ParagraphStyle(
        'TableHeader', parent=styles['Normal'],
        fontSize=9, leading=11, textColor=colors.white,
        fontName='Helvetica-Bold'
    )
    table_cell_style = ParagraphStyle(
        'TableCell', parent=styles['Normal'],
        fontSize=9, leading=12
    )
    task_step_style = ParagraphStyle(
        'TaskStep', parent=styles['Normal'],
        fontSize=9, leading=13, leftIndent=5,
        textColor=colors.HexColor('#222222')
    )
    meta_style = ParagraphStyle(
        'MetaStyle', parent=styles['Normal'],
        fontSize=10, leading=14, spaceAfter=3,
        textColor=colors.HexColor('#444444')
    )

    story = []

    # Title
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph(
        f"Project Plan: {plan.get('project_name', 'Untitled Project')}",
        title_style
    ))
    story.append(Spacer(1, 0.3*cm))

    # Meta info
    meta_data = [
        [Paragraph("<b>Tech Stack</b>", table_cell_style),
         Paragraph(plan.get('tech_stack', 'N/A'), table_cell_style)],
        [Paragraph("<b>Total Weeks</b>", table_cell_style),
         Paragraph(str(plan.get('total_weeks', len(plan.get('milestones', [])))), table_cell_style)],
    ]
    meta_table = Table(meta_data, colWidths=[4*cm, 13*cm])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e8f0fe')),
        ('BACKGROUND', (1, 0), (1, -1), colors.HexColor('#f8f9fa')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.5*cm))

    # Project Overview
    story.append(Paragraph("Project Overview", section_style))
    if plan.get('project_overview'):
        story.append(Paragraph(plan['project_overview'], body_style))
    if plan.get('assumptions'):
        story.append(Paragraph(f"<b>Assumptions:</b> {plan['assumptions']}", body_style))
    if plan.get('constraints'):
        story.append(Paragraph(f"<b>Constraints:</b> {plan['constraints']}", body_style))
    story.append(Spacer(1, 0.5*cm))

    # Milestones
    milestones = plan.get('milestones', [])

    for idx, ms in enumerate(milestones):
        week      = ms.get('week', idx + 1)
        phase     = ms.get('phase', 'Phase')
        desc      = ms.get('description', '')
        deliv     = ms.get('deliverable', '')
        deps      = ms.get('dependencies', [])
        risks     = ms.get('risks', [])
        # Use expanded_tasks if available, otherwise fallback to tasks
        tasks = ms.get('expanded_tasks', []) or ms.get('tasks', [])
        best_practice = ms.get('best_practices', '')
        pitfalls     = ms.get('pitfalls', [])
        mitigations  = ms.get('mitigations', [])

        if idx > 0:
            story.append(PageBreak())

        # Week banner
        story.append(Paragraph(f"  Week {week}:  {phase}", week_style))
        story.append(Spacer(1, 0.2*cm))

        # Phase description
        if desc:
            story.append(Paragraph("<b>Phase Description:</b>", label_style))
            story.append(Paragraph(desc, body_style))

        # Deliverable + Dependencies
        info_rows = []
        if deliv:
            info_rows.append([
                Paragraph("<b>Deliverable</b>", table_cell_style),
                Paragraph(deliv, table_cell_style)
            ])
        if deps:
            info_rows.append([
                Paragraph("<b>Dependencies</b>", table_cell_style),
                Paragraph(", ".join(str(d) for d in deps), table_cell_style)
            ])
        if info_rows:
            info_table = Table(info_rows, colWidths=[4*cm, 13*cm])
            info_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#dce8f5')),
                ('BACKGROUND', (1, 0), (1, -1), colors.HexColor('#f4f8ff')),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#aaaaaa')),
                ('LEFTPADDING', (0, 0), (-1, -1), 8),
                ('RIGHTPADDING', (0, 0), (-1, -1), 8),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ]))
            story.append(info_table)
            story.append(Spacer(1, 0.3*cm))

        # ── Tasks Table ────────────────────────────────────────────────────
        if tasks:
            story.append(Paragraph("Task Breakdown", subheading_style))

            task_data = [[
                Paragraph("Task Name", table_header_style),
                Paragraph("Effort", table_header_style),
                Paragraph("Step-by-Step Details", table_header_style),
            ]]

            for t in tasks:
                if isinstance(t, str):
                    t_name  = t
                    t_days  = "—"
                    t_desc  = "Complete task as described in phase description."
                    t_tools = []
                else:
                    t_name  = t.get('name', 'Unnamed Task')
                    t_days  = str(t.get('effort_days', '—'))
                    t_desc  = t.get('description', '')
                    t_tools = t.get('tools', [])

                # Format description into steps
                if t_desc:
                    steps = re.split(r';\s*|\n+', t_desc)
                    steps = [s.strip() for s in steps if s.strip()]
                    formatted = "<br/>".join(
                        f"{s}" if s and s[0].isdigit() else f"• {s}"
                        for s in steps if s
                    )
                else:
                    formatted = "• Refer to phase description for full context."

                if t_tools:
                    formatted += f"<br/><i>Tools: {', '.join(t_tools)}</i>"

                effort_str = f"{t_days}d" if t_days != '—' else '—'

                task_data.append([
                    Paragraph(f"<b>{t_name}</b>", table_cell_style),
                    Paragraph(effort_str, table_cell_style),
                    Paragraph(formatted, task_step_style),
                ])

            task_table = Table(
                task_data,
                colWidths=[4.5*cm, 1.5*cm, 11.2*cm],
                repeatRows=1
            )
            task_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1),
                 [colors.HexColor('#f0f5ff'), colors.white]),
                ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#bbbbbb')),
                ('LEFTPADDING', (0, 0), (-1, -1), 6),
                ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('LINEBELOW', (0, 0), (-1, 0), 1.5, colors.darkblue),
            ]))
            story.append(task_table)
            story.append(Spacer(1, 0.3*cm))

        # ── Best Practices ─────────────────────────────────────────────────
        if best_practice:
            story.append(Paragraph("Best Practices", subheading_style))
            story.append(Paragraph(best_practice, body_style))
            story.append(Spacer(1, 0.2*cm))

        # ── Risks ──────────────────────────────────────────────────────────
        if risks:
            story.append(Paragraph("Risks", subheading_style))
            for r in risks:
                story.append(Paragraph(f"⚠  {r}", risk_style))
            story.append(Spacer(1, 0.2*cm))

        # ── Pitfalls & Mitigations ─────────────────────────────────────────
        if pitfalls:
            story.append(Paragraph("Pitfalls & Mitigations", subheading_style))
            pm_data = [[
                Paragraph("Potential Pitfall", table_header_style),
                Paragraph("Mitigation Strategy", table_header_style),
            ]]
            padded_mit = mitigations + ["No mitigation defined."] * max(0, len(pitfalls) - len(mitigations))
            for p, m in zip(pitfalls, padded_mit):
                pm_data.append([
                    Paragraph(f"⚠  {p}", table_cell_style),
                    Paragraph(f"✓  {m}", table_cell_style),
                ])
            pm_table = Table(pm_data, colWidths=[7.5*cm, 9.7*cm], repeatRows=1)
            pm_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#8B0000')),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1),
                 [colors.HexColor('#fff0f0'), colors.white]),
                ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#ccaaaa')),
                ('LEFTPADDING', (0, 0), (-1, -1), 6),
                ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                ('TOPPADDING', (0, 0), (-1, -1), 5),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ]))
            story.append(pm_table)
            story.append(Spacer(1, 0.3*cm))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    return buffer.getvalue()

# =========================================================
# HELPER: Extract JSON from LLM response (robust)
# =========================================================
def extract_json_from_llm_response(text: str) -> dict:
    # Remove markdown code fences
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        text = match.group(1)
    else:
        # Find the first { and its matching }
        start = text.find('{')
        if start == -1:
            return None
        brace_count = 0
        for i in range(start, len(text)):
            if text[i] == '{':
                brace_count += 1
            elif text[i] == '}':
                brace_count -= 1
                if brace_count == 0:
                    text = text[start:i+1]
                    break
    # Remove trailing commas
    text = re.sub(r',\s*}', '}', text)
    text = re.sub(r',\s*]', ']', text)
    try:
        return json.loads(text)
    except:
        return None

# =========================================================
# HELPER: Auto-enrich plan with fallback
# =========================================================
async def auto_enrich_plan(plan: dict) -> dict:
    # If already enriched, return as-is
    if any(ms.get('expanded_tasks') for ms in plan.get('milestones', [])):
        return plan

    instruction = (
        "For each milestone, expand every task into 3-5 detailed subtasks. "
        "For each subtask, provide a 'name', a 'description' (numbered steps), "
        "a 'tools' list, and 'effort_days' (fractional). "
        "Also add 'best_practices' (string), 'pitfalls' (array), and 'mitigations' (array) per milestone. "
        "Return the enriched JSON with these fields added under each milestone."
    )

    # Try /api/enrich-plan first
    target = f"{COLAB_CORE_TUNNEL_URL.rstrip('/')}/api/enrich-plan"
    try:
        resp = requests.post(target, json={"plan": plan, "instruction": instruction}, headers=TUNNEL_HEADERS, timeout=180)
        if resp.status_code == 200:
            data = resp.json()
            enriched = data.get("enriched_plan")
            if enriched and any(ms.get('expanded_tasks') for ms in enriched.get('milestones', [])):
                return enriched
    except Exception as e:
        print(f"[ENRICH] enrich-plan failed: {e}")

    # Fallback: use /api/chat with a prompt
    print("[ENRICH] Fallback: using /api/chat")
    plan_str = json.dumps(plan, indent=2)
    prompt = (
        "You are a senior project manager. I have a project plan in JSON format. "
        "Please enrich it as follows:\n"
        "- For each milestone, add 'expanded_tasks' – expand each original task into 3-5 detailed subtasks. "
        "Each subtask must have 'name', 'description' (numbered steps), 'tools' (list), and 'effort_days' (fractional).\n"
        "- Add 'best_practices' (string) per milestone.\n"
        "- Add 'pitfalls' (array of strings) and 'mitigations' (array of strings) per milestone.\n"
        "Return ONLY the enriched JSON. Do not include any extra text or markdown.\n\n"
        f"Plan:\n{plan_str}"
    )
    try:
        chat_resp = requests.post(
            f"{COLAB_CORE_TUNNEL_URL.rstrip('/')}/api/chat",
            json={"document": prompt},
            headers=TUNNEL_HEADERS,
            timeout=180
        )
        if chat_resp.status_code == 200:
            data = chat_resp.json()
            enriched_text = data.get("architecture_strategy", "")
            if enriched_text:
                enriched = extract_json_from_llm_response(enriched_text)
                if enriched and any(ms.get('expanded_tasks') for ms in enriched.get('milestones', [])):
                    return enriched
    except Exception as e:
        print(f"[ENRICH] fallback chat failed: {e}")

    return plan  # fallback to original

# =========================================================
# ENDPOINTS
# =========================================================

@app.post("/api/upload-spec")
async def upload_spec(file: UploadFile = File(...)):
    content = extract_text_from_file(await file.read(), file.filename)
    match = re.search(r"<tech_spec>(.*?)</tech_spec>", content, re.DOTALL)
    payload = match.group(1).strip() if match else content.strip()

    start = time.time()
    final = compiled_graph.invoke({
        "raw_payload": payload,
        "extracted_requirements": "",
        "ambiguity_matrix": "",
        "technical_architecture_blueprint": ""
    })
    duration = round(time.time() - start, 2)

    return {
        "status": "success",
        "filename": file.filename,
        "execution_duration_seconds": duration,
        "extracted_requirements": robust_format(final["extracted_requirements"]),
        "ambiguity_matrix": robust_format(final["ambiguity_matrix"]),
        "technical_architecture_blueprint": robust_format(final["technical_architecture_blueprint"])
    }

@app.post("/api/upload-and-plan")
async def upload_and_generate_plan(
    file: UploadFile = File(...),
    tech_stack: str = Form(...)
):
    file_bytes = await file.read()
    extracted_text = extract_text_from_file(file_bytes, file.filename.lower())
    match = re.search(r"<tech_spec>(.*?)</tech_spec>", extracted_text, re.DOTALL)
    final_payload = match.group(1).strip() if match else extracted_text.strip()

    if not tech_stack:
        raise HTTPException(status_code=400, detail="tech_stack parameter is required.")

    target_endpoint = f"{COLAB_CORE_TUNNEL_URL.rstrip('/')}/api/generate-plan"
    try:
        response = requests.post(
            target_endpoint,
            json={"document": final_payload, "tech_stack": tech_stack},
            headers=TUNNEL_HEADERS,
            timeout=180
        )
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail=response.text)
        data = response.json()
        return {
            "status": "success",
            "filename": file.filename,
            "tech_stack": tech_stack,
            "plan": data.get("plan", {}),
            "raw_output": data.get("raw_output", ""),
            "extracted_text_preview": final_payload[:500]
        }
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="Timeout from cloud core.")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Plan generation error: {str(e)}")

@app.post("/api/download-plan-pdf")
async def download_plan_pdf(plan: dict):
    if not plan:
        raise HTTPException(status_code=400, detail="Plan data is required.")

    # Auto-enrich using LLM (fallback mechanism)
    enriched_plan = await auto_enrich_plan(plan)

    try:
        pdf_bytes = generate_plan_pdf(enriched_plan)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=project_plan.pdf"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {str(e)}")

@app.post("/api/enrich-sdd")
async def enrich_sdd_proxy_endpoint(payload: dict):
    sdd_text = payload.get("sdd_text", "").strip()
    instruction = payload.get("instruction", "").strip()
    if not sdd_text:
        raise HTTPException(status_code=400, detail="Missing 'sdd_text' in request body.")
    target_payload = {"sdd_text": sdd_text}
    if instruction:
        target_payload["instruction"] = instruction
    target_endpoint = f"{COLAB_CORE_TUNNEL_URL.rstrip('/')}/api/enrich-sdd"
    try:
        response = requests.post(
            target_endpoint,
            json=target_payload,
            headers=TUNNEL_HEADERS,
            timeout=120
        )
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail=response.text)
        data = response.json()
        return {
            "status": "success",
            "enriched_sdd": data.get("enriched_sdd", "")
        }
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="Timeout from cloud core.")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"SDD enrichment error: {str(e)}")
@app.post("/api/chat")
async def chat_proxy(payload: dict):
    """
    Forward chat requests to the core /api/chat endpoint.
    """
    target_endpoint = f"{COLAB_CORE_TUNNEL_URL.rstrip('/')}/api/chat"
    try:
        response = requests.post(
            target_endpoint,
            json=payload,
            headers=TUNNEL_HEADERS,
            timeout=180
        )
        if response.status_code == 200:
            return response.json()
        else:
            raise HTTPException(status_code=response.status_code, detail=response.text)
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="Timeout from cloud core.")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Chat proxy error: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("file_service:app", host="127.0.0.1", port=8002, reload=True)
