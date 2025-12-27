import pandas as pd
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import os

def create_vector_database():
    """
    Create and populate ChromaDB with course information
    """
    print("Loading course data...")
    
    # Load CSV files
    df_courses = pd.read_csv('./data/courses_complete.csv')
    df_prereqs = pd.read_csv('./data/prerequisites_complete.csv')
    df_semesters = pd.read_csv('./data/semester_wise_courses.csv')
    
    print(f"Loaded {len(df_courses)} courses")
    
    # Initialize ChromaDB
    print("\nInitializing ChromaDB...")
    client = chromadb.PersistentClient(path="./chroma_db")
    
    # Delete existing collection if it exists
    try:
        client.delete_collection("courses")
        print("Deleted existing collection")
    except:
        pass
    
    # Create new collection
    collection = client.create_collection(
        name="courses",
        metadata={"description": "Air University BSCS Course Information"}
    )
    
    # Initialize embedding model
    print("\nLoading embedding model (this may take a moment)...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Embedding model loaded successfully!")
    
    # Prepare documents for embedding
    print("\nPreparing course documents...")
    documents = []
    metadatas = []
    ids = []
    
    for idx, row in df_courses.iterrows():
        # Create rich text document for each course
        doc_text = f"""
Course: {row['course_name']} ({row['course_code']})
Category: {row['category']}
Credits: {row['credits']} ({row['credit_structure']})
Difficulty Level: {row['difficulty']}/5
Semester: {row['semester_offered']}
Prerequisites: {row['prerequisites'] if pd.notna(row['prerequisites']) else 'None'}

Description: {row['description']}
        """
        
        documents.append(doc_text.strip())
        
        # Store metadata
        metadatas.append({
            'course_code': str(row['course_code']),
            'course_name': str(row['course_name']),
            'category': str(row['category']),
            'credits': int(row['credits']),
            'difficulty': int(row['difficulty']),
            'semester': str(row['semester_offered']),
            'prerequisites': str(row['prerequisites']) if pd.notna(row['prerequisites']) else 'None'
        })
        
        ids.append(f"course_{idx}")
    
    # Generate embeddings
    print(f"\nGenerating embeddings for {len(documents)} courses...")
    embeddings = embedding_model.encode(documents, show_progress_bar=True)
    
    # Add to ChromaDB
    print("\nAdding courses to vector database...")
    collection.add(
        embeddings=embeddings.tolist(),
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
    print(f"\n✅ Successfully added {len(documents)} courses to vector database!")
    
    # Add prerequisite information as separate documents
    print("\nAdding prerequisite relationships...")
    prereq_docs = []
    prereq_metas = []
    prereq_ids = []
    
    # Group prerequisites by course
    prereq_grouped = df_prereqs.groupby('course_code')['prereq_code'].apply(list).to_dict()
    
    for course_code, prereq_list in prereq_grouped.items():
        course_info = df_courses[df_courses['course_code'] == course_code]
        if not course_info.empty:
            course_name = course_info.iloc[0]['course_name']
            prereq_names = []
            for prereq_code in prereq_list:
                prereq_info = df_courses[df_courses['course_code'] == prereq_code]
                if not prereq_info.empty:
                    prereq_names.append(prereq_info.iloc[0]['course_name'])
            
            prereq_text = f"""
Prerequisites for {course_name} ({course_code}):
Required courses: {', '.join([f"{prereq_list[i]} ({prereq_names[i]})" for i in range(len(prereq_list)) if i < len(prereq_names)])}

Students must complete {', '.join(prereq_list)} before enrolling in {course_code}.
            """
            
            prereq_docs.append(prereq_text.strip())
            prereq_metas.append({
                'type': 'prerequisite',
                'course_code': course_code,
                'course_name': course_name
            })
            prereq_ids.append(f"prereq_{course_code}")
    
    if prereq_docs:
        prereq_embeddings = embedding_model.encode(prereq_docs, show_progress_bar=True)
        collection.add(
            embeddings=prereq_embeddings.tolist(),
            documents=prereq_docs,
            metadatas=prereq_metas,
            ids=prereq_ids
        )
        print(f"✅ Added {len(prereq_docs)} prerequisite relationships")
    
    # Add semester planning information
    print("\nAdding semester planning information...")
    sem_docs = []
    sem_metas = []
    sem_ids = []
    
    for semester in sorted(df_semesters['semester'].unique()):
        sem_courses = df_semesters[df_semesters['semester'] == semester]
        course_list = []
        for _, course in sem_courses.iterrows():
            course_list.append(f"{course['course_code']} - {course['course_name']} ({course['category']})")
        
        sem_text = f"""
Semester {semester} Courses:
{chr(10).join(course_list)}

Total courses in Semester {semester}: {len(course_list)}
        """
        
        sem_docs.append(sem_text.strip())
        sem_metas.append({
            'type': 'semester_plan',
            'semester': int(semester)
        })
        sem_ids.append(f"semester_{semester}")
    
    if sem_docs:
        sem_embeddings = embedding_model.encode(sem_docs, show_progress_bar=True)
        collection.add(
            embeddings=sem_embeddings.tolist(),
            documents=sem_docs,
            metadatas=sem_metas,
            ids=sem_ids
        )
        print(f"✅ Added semester planning for {len(sem_docs)} semesters")
    
    # Test the database
    print("\n" + "="*50)
    print("Testing the vector database...")
    print("="*50)
    
    test_queries = [
        "What are the programming courses?",
        "Tell me about database courses",
        "What are the prerequisites for Operating Systems?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        query_embedding = embedding_model.encode([query])[0]
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=2
        )
        print(f"Found {len(results['documents'][0])} results")
        for i, doc in enumerate(results['documents'][0]):
            print(f"\n  Result {i+1}: {doc[:150]}...")
    
    print("\n" + "="*50)
    print("✅ Vector database created successfully!")
    print("="*50)
    print(f"\nDatabase location: ./chroma_db")
    print(f"Total documents: {collection.count()}")
    print("\nYou can now run the chatbot application!")

if __name__ == "__main__":
    create_vector_database()