from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
import numpy as np 
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os 
api_key = os.getenv("OPENAI_API_KEY")

# load_dotenv()

def create_rag(pdf_path):
    # Load PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings()

    # Store in FAISS
    db = FAISS.from_documents(chunks, embeddings)

    return db

def query_rag(db, query):
    import os
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENAI_API_KEY")

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        api_key=api_key
    )

    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(query)

    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
    Answer based on the context:

    {context}

    Question: {query}
    """

    response = llm.invoke(prompt)

    return response.content

def analyze_match(db, job_description):
    # 🔥 REAL SCORE
    import os
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENAI_API_KEY")

    real_score = calculate_similarity(db, job_description)

    retriever = db.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(job_description)

    context = "\n\n".join([d.page_content for d in docs])
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        api_key=api_key
    )

    prompt = f"""
    You are an ATS system.

    Resume Content:
    {context}

    Job Description:
    {job_description}

    Provide:
    - Missing Skills
    - Strengths
    - Suggestions
    """

    response = llm.invoke(prompt)

    return f"""
    Match Score: {real_score}%

    {response.content}
    """

def calculate_similarity(db, job_description):
    import numpy as np
    from langchain_community.embeddings import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings()

    # Embed job description
    jd_embedding = embeddings.embed_query(job_description)

    # Retrieve relevant resume chunks
    docs = db.similarity_search(job_description, k=5)

    # Create embeddings for resume chunks
    resume_embeddings = []
    for doc in docs:
        emb = embeddings.embed_query(doc.page_content)
        resume_embeddings.append(emb)

    # Compute cosine similarity
    similarities = []
    for emb in resume_embeddings:
        sim = np.dot(jd_embedding, emb) / (
            np.linalg.norm(jd_embedding) * np.linalg.norm(emb)
        )
        similarities.append(sim)

    # Average similarity
    score = np.mean(similarities)

    return round(score * 100, 2)
