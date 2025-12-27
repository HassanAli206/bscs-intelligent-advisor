import pandas as pd
from typing import List, Dict, Set, Tuple

class CourseValidator:
    """
    Central academic rule engine for BS Computer Science
    Used by both Planner and Chatbot
    """

    def __init__(self, courses_csv: str, prereqs_csv: str):
        self.df_courses = pd.read_csv(courses_csv)
        self.df_prereqs = pd.read_csv(prereqs_csv)

        # Build prerequisite dictionary
        self.prereq_dict = {}
        for _, row in self.df_prereqs.iterrows():
            self.prereq_dict.setdefault(row['course_code'], []).append(row['prereq_code'])

    # ---------------- BASIC LOOKUPS ---------------- #

    def get_course_info(self, course_code: str) -> Dict:
        course = self.df_courses[self.df_courses['course_code'] == course_code]
        return None if course.empty else course.iloc[0].to_dict()

    def get_prerequisites(self, course_code: str) -> List[str]:
        return self.prereq_dict.get(course_code, [])

    # ---------------- PREREQUISITE LOGIC ---------------- #

    def can_take_course(
        self,
        course_code: str,
        completed_courses: List[str]
    ) -> Tuple[bool, List[str]]:
        prereqs = self.get_prerequisites(course_code)
        missing = [p for p in prereqs if p not in completed_courses]
        return len(missing) == 0, missing

    def get_all_prerequisites_recursive(
        self,
        course_code: str,
        visited: Set[str] = None
    ) -> Set[str]:
        if visited is None:
            visited = set()

        for prereq in self.get_prerequisites(course_code):
            if prereq not in visited:
                visited.add(prereq)
                self.get_all_prerequisites_recursive(prereq, visited)

        return visited

    # ---------------- SEMESTER & CATEGORY ---------------- #

    def get_courses_by_semester(self, semester: int) -> List[Dict]:
        df = self.df_courses[
            self.df_courses['semester_offered'].astype(str) == str(semester)
        ]
        return df.to_dict('records')

    def get_courses_by_category(self, category: str) -> List[Dict]:
        return self.df_courses[
            self.df_courses['category'] == category
        ].to_dict('records')

    # ---------------- LOAD ANALYSIS ---------------- #

    def calculate_semester_load(self, course_codes: List[str]) -> Dict:
        df = self.df_courses[self.df_courses['course_code'].isin(course_codes)]

        return {
            "total_credits": int(df['credits'].sum()),
            "average_difficulty": round(df['difficulty'].mean(), 2) if not df.empty else 0,
            "num_courses": len(df),
            "courses": df[['course_code', 'course_name', 'credits', 'difficulty']].to_dict('records')
        }

    # ---------------- SUGGESTIONS ---------------- #

    def suggest_next_courses(
        self,
        completed_courses: List[str]
    ) -> List[Dict]:
        suggestions = []

        for _, course in self.df_courses.iterrows():
            code = course['course_code']
            if code in completed_courses:
                continue

            can_take, _ = self.can_take_course(code, completed_courses)
            if can_take:
                suggestions.append(course.to_dict())

        return suggestions

    # ---------------- PLAN VALIDATION ---------------- #

    def validate_semester_plan(
        self,
        planned_courses: List[str],
        completed_courses: List[str]
    ) -> Dict:
        issues, warnings = [], []

        for course in planned_courses:
            can_take, missing = self.can_take_course(course, completed_courses)
            if not can_take:
                issues.append(
                    f"{course}: Missing prerequisite(s): {', '.join(missing)}"
                )

        load = self.calculate_semester_load(planned_courses)

        if load['total_credits'] > 18:
            warnings.append(f"High load: {load['total_credits']} credits")

        if load['average_difficulty'] >= 4:
            warnings.append(f"High difficulty average: {load['average_difficulty']}")

        hard_courses = [c for c in load['courses'] if c['difficulty'] >= 4]
        if len(hard_courses) >= 3:
            warnings.append("Too many difficult courses (4+/5)")

        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "warnings": warnings,
            "load": load
        }

    # ---------------- EXPLAINABILITY ---------------- #

    def explain_rejection(self, course_code: str, completed_courses: List[str]) -> str:
        can_take, missing = self.can_take_course(course_code, completed_courses)
        if can_take:
            return "Eligible to take"
        return f"Missing prerequisite(s): {', '.join(missing)}"

    def get_course_chain(self, course_code: str) -> List[str]:
        prereqs = self.get_all_prerequisites_recursive(course_code)
        df = self.df_courses[self.df_courses['course_code'].isin(prereqs)]

        def safe_sem(x):
            try:
                return int(x)
            except:
                return 999

        df = df.copy()
        df['sem_num'] = df['semester_offered'].apply(safe_sem)
        df = df.sort_values('sem_num')

        return df['course_code'].tolist()
