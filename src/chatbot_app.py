import streamlit as st
import pandas as pd
import sqlite3
import json
import chromadb
import requests
import networkx as nx
from sentence_transformers import SentenceTransformer
from pulp import *

from helper_functions import CourseValidator

# =====================================================
# STREAMLIT CONFIG
# =====================================================

st.set_page_config(
    page_title="Air University BSCS Advisor",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Air University BS Computer Science Advisor")
st.caption("Personalized Academic Planner + AI Advisor")

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    courses = pd.read_csv("data/courses_complete.csv")
    prereqs = pd.read_csv("data/prerequisites_complete.csv")
    semesters = pd.read_csv("data/semester_wise_courses.csv")
    return courses, prereqs, semesters

courses, prereqs, semesters = load_data()

# =====================================================
# COURSE VALIDATOR (Academic Brain)
# =====================================================

@st.cache_resource
def get_validator():
    return CourseValidator(
        courses_csv="data/courses_complete.csv",
        prereqs_csv="data/prerequisites_complete.csv"
    )

validator = get_validator()

# =====================================================
# PREREQUISITE GRAPH
# =====================================================

G = nx.DiGraph()
for _, row in prereqs.iterrows():
    G.add_edge(row["prereq_code"], row["course_code"])
G.add_nodes_from(courses["course_code"])

# =====================================================
# VECTOR DATABASE
# =====================================================

@st.cache_resource
def get_collection():
    client = chromadb.PersistentClient(path="./chroma_db")
    return client.get_collection("courses")

collection = get_collection()
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# =====================================================
# SQLITE STUDENT DATABASE
# =====================================================

conn = sqlite3.connect("students.db", check_same_thread=False)
c = conn.cursor()

GRADE_TO_GPA = {
    "A": 4.0, "A-": 3.7, "B+": 3.3, "B": 3.0,
    "B-": 2.7, "C+": 2.3, "C": 2.0,
    "C-": 1.7, "D": 1.0, "F": 0.0
}

def load_student_data(student_id):
    c.execute(
        "SELECT current_semester, cgpa FROM student_profile WHERE student_id=?",
        (student_id,)
    )
    row = c.fetchone()
    current_sem, cgpa = row if row else (0, 0.0)

    c.execute(
        "SELECT course_code, grade FROM student_grades WHERE student_id=?",
        (student_id,)
    )

    completed, backlogs = [], []
    for code, grade in c.fetchall():
        if GRADE_TO_GPA.get(grade, 0) >= 2.0:
            completed.append(code)
        else:
            backlogs.append(code)

    return {
        "current_semester": current_sem,
        "cgpa": cgpa,
        "completed": completed,
        "backlogs": backlogs
    }

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def get_courses_up_to_semester(sem):
    return semesters[semesters["semester"] <= sem]["course_code"].tolist()

def get_courses_in_semester(sem):
    return semesters[semesters["semester"] == sem]["course_code"].tolist()

def build_student_context(student_id):
    data = load_student_data(student_id)

    max_credits = 21 if data["cgpa"] >= 3 else 18 if data["cgpa"] >= 2.5 else 15
    next_sem = data["current_semester"] + 1

    eligible, blocked = [], {}

    for code in get_courses_in_semester(next_sem):
        ok, missing = validator.can_take_course(code, data["completed"])
        if ok:
            eligible.append(code)
        else:
            blocked[code] = missing

    return f"""
STUDENT PROFILE
---------------
Semester Completed: {data['current_semester']}
CGPA: {data['cgpa']}
Max Credits Allowed: {max_credits}

ACADEMIC STATUS
---------------
Completed Courses: {', '.join(data['completed']) or 'None'}
Backlogs: {', '.join(data['backlogs']) or 'None'}

NEXT SEMESTER ({next_sem})
---------------
Eligible Courses: {', '.join(eligible) or 'None'}
Blocked Courses:
{json.dumps(blocked, indent=2)}
"""

# =====================================================
# UI TABS
# =====================================================

tab1, tab2 = st.tabs(["🗣️ Chat with Advisor", "🎯 Personalized Plan"])

# =====================================================
# TAB 1 — CHAT
# =====================================================

with tab1:
    student_id = st.text_input("Student ID", "CS2025-001")
    advisor_style = st.selectbox(
        "Advisor Style",
        ["Strict Academic Advisor", "Supportive Mentor", "Career-Oriented Advisor"]
    )

    if "chat" not in st.session_state:
        st.session_state.chat = []

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question := st.chat_input("Ask your academic question..."):
        st.session_state.chat.append({"role": "user", "content": question})

        with st.spinner("Advisor is thinking..."):
            emb = embedder.encode([question])[0]
            results = collection.query(
                query_embeddings=[emb.tolist()],
                n_results=5
            )
            kb_context = "\n".join(results["documents"][0])
            student_context = build_student_context(student_id)

            prompt = f"""
You are an academic advisor for BS Computer Science at Air University.

Advisor Style: {advisor_style}

RULES:
- Use student data strictly
- Do not suggest ineligible courses
- Explain reasons clearly
- Warn if workload risks CGPA

{student_context}

COURSE KNOWLEDGE:
{kb_context}

STUDENT QUESTION:
{question}

Give a clear, reasoned answer.
"""

            try:
                r = requests.post(
                    "http://localhost:11434/api/generate",
                    json={"model": "llama3:8b", "prompt": prompt, "stream": False}
                )
                answer = r.json().get("response", "Error generating response")
            except:
                answer = "⚠️ Ollama server not running."

        st.session_state.chat.append({"role": "assistant", "content": answer})
        with st.chat_message("assistant"):
            st.markdown(answer)

# =====================================================
# TAB 2 — PERSONALIZED PLANNER (FULLY FIXED)
# =====================================================

with tab2:
    st.header("📅 Optimized Semester Planning")

    col1, col2 = st.columns(2)

    with col1:
        student_id = st.text_input("Student ID", "CS2025-001", key="planner_id")
        data = load_student_data(student_id)

        current_sem = st.selectbox(
            "Current Semester Completed",
            list(range(0, 9)),
            index=data["current_semester"]
        )

        auto_completed = list(
            set(data["completed"]) | set(get_courses_up_to_semester(current_sem))
        )

        completed = st.multiselect(
            "Completed Courses",
            courses["course_code"].tolist(),
            default=auto_completed
        )

        backlogs = st.multiselect(
            "Backlog Courses (must be retaken)",
            courses["course_code"].tolist(),
            default=data["backlogs"]
        )

        completed = [c for c in completed if c not in backlogs]

    with col2:
        w_progress = st.slider("Prefer higher credits", 5, 30, 15)
        w_retake = st.slider("Prioritize backlogs", 10, 60, 40)
        w_diff = st.slider("Avoid difficult courses", 0.5, 5.0, 2.0)

    if st.button("Generate Optimal Plan"):
        next_sem = current_sem + 1
        max_credits = 21 if data["cgpa"] >= 3 else 18 if data["cgpa"] >= 2.5 else 15

        candidates = list(set(get_courses_in_semester(next_sem) + backlogs))

        eligible = []
        for code in candidates:
            if code in completed:
                continue
            ok, _ = validator.can_take_course(code, completed)
            if ok:
                row = courses[courses["course_code"] == code].iloc[0].to_dict()
                row["is_backlog"] = code in backlogs
                eligible.append(row)

        df = pd.DataFrame(eligible)

        if df.empty:
            st.warning("No eligible courses found.")
        else:
            prob = LpProblem("SemesterPlan", LpMaximize)
            x = LpVariable.dicts("take", df["course_code"], cat="Binary")

            for code in backlogs:
                if code in x:
                    prob += x[code] == 1

            prob += lpSum(
                w_progress * df.iloc[i]["credits"] * x[c] +
                w_retake * (100 if df.iloc[i]["is_backlog"] else 0) * x[c] -
                w_diff * df.iloc[i]["difficulty"] * x[c]
                for i, c in enumerate(df["course_code"])
            )

            prob += lpSum(
                df.iloc[i]["credits"] * x[c]
                for i, c in enumerate(df["course_code"])
            ) <= max_credits

            prob.solve(PULP_CBC_CMD(msg=0))

            chosen = [c for c in df["course_code"] if x[c].value() == 1]
            result = df[df["course_code"].isin(chosen)]

            st.success(f"Recommended {len(result)} courses | {result['credits'].sum()}/{max_credits} credits")
            st.dataframe(result[["course_code", "course_name", "credits", "difficulty", "category"]])
