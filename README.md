# Air University Intelligent Academic Advisor

An **AI-powered academic advising system** designed specifically for **Air University BS Computer Science** students (Fall 2025 Curriculum).

This project combines **conversational AI** with **mathematical optimization** to provide personalized, accurate, and actionable course planning — far beyond a simple chatbot.

## Key Features

### Chat Advisor Tab
- Natural language interaction using **Ollama (Llama 3 8B)** + **RAG (Retrieval-Augmented Generation)**
- Powered by **ChromaDB** vector database and **Sentence Transformers** for semantic search
- Answers questions about:
  - Prerequisites & corequisites
  - Course descriptions & difficulty
  - Semester planning
  - Specialization paths (AI/ML, Cybersecurity, etc.)

### Personalized Planner Tab
- **Mathematical Optimization** using **PuLP** (Integer Linear Programming)
- **Smart Course Recommendations** based on:
  - Current semester completed
  - CGPA (determines credit limit: 15 / 18 / 21)
  - Completed courses & grades
  - Backlogs (automatically prioritized for retake)
- **Backlog Handling Logic**:
  - Forces inclusion of all backlog courses
  - Includes all regular courses of the next semester
  - Automatically drops one regular course (if needed) to stay within credit limit
- **Dynamic Difficulty Adjustment**:
  - Identifies strong/weak subject categories from your grades
  - Prefers courses in strong areas
  - Warns about overload in weak areas

### Analytics Dashboard
- **Graduation Progress Bar** (137 total credits)
- **Real-time CGPA Calculator**
- **Per-Semester GPA Trend Chart** (Altair)
- **Category Performance Analysis** (bar chart showing average GPA by subject area)
- **Persistent Student Records** using SQLite

## Tech Stack

- **Streamlit** – Interactive web interface
- **Ollama + Llama3:8b** – Local LLM for natural responses
- **ChromaDB + Sentence Transformers** – Vector search for accurate course info
- **PuLP** – Optimization engine for course planning
- **NetworkX** – Prerequisite graph modeling
- **Pandas & Altair** – Data processing and visualizations
- **SQLite** – Persistent student profiles and grades

## Project Structure

```
COURSE-ADVISOR-CHATBOT/
├── data/
│   ├── courses_complete.csv
│   ├── prerequisites_complete.csv
│   └── semester_wise_courses.csv
├── chroma_db/                  # Vector database (auto-generated)
├── students.db                 # SQLite DB for student records
├── src/
│   ├── chatbot_app.py          # Main Streamlit application
│   └── vectordb_setup.py       # Script to populate ChromaDB
├── requirements.txt
└── README.md
```

## Setup Instructions

### 1. Clone & Setup Environment
```bash
git clone <your-repo-url>
cd course-advisor-chatbot

python -m venv venv
source venv/bin/activate        # Linux/macOS
# or
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 2. Install & Run Ollama (Local LLM)
```bash
# Install Ollama: https://ollama.com/download
ollama pull llama3:8b
ollama serve                    # Run in background
```

### 3. Populate Vector Database (One-time)
```bash
python src/vectordb_setup.py
```

### 4. Launch the Advisor
```bash
streamlit run src/chatbot_app.py
```

Open in browser: `http://localhost:8501`

## Data Sources
All data is sourced from official Air University documents:
- **BS Computer Science Revised Curriculum 2025**
- **BS Computer Science Revised Curriculum 2023**
- Total: 137 credit hours

## Future Enhancements
- Multi-semester planning (2–4 semesters ahead)
- Timetable clash detection
- Export recommendations as PDF
- Integration with university portal
- Voice input/output support

## License
MIT License

---
**Built for Air University BS Computer Science Students**  
Department of Computer Science  
Faculty of Computing and Artificial Intelligence (FCAI)  
Air University, Islamabad  
December 2025