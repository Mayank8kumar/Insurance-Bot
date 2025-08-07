import os
import asyncio
from dotenv import load_dotenv
import google.generativeai as genai
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain


load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

def ensure_event_loop():
    '''
    To handle the multi-threading / Script runner
    '''
    try:
        asyncio.get_event_loop()
    except RuntimeError:
        asyncio.set_event_loop(asyncio.new_event_loop())


def get_pdf_texts(pdf_docs):
    '''
    Extracts all the text from the pdf from each page. 
    '''
    text=''
    for pdf in pdf_docs:
        pdf_reader=PdfReader(pdf)
        for page in pdf_reader.pages:
            text+=page.extract_text()
    
    return text

def get_vector_store(text_chunks):
    # Ensure a working event loop for this thread (important for Streamlit)
    ensure_event_loop()

    embeddings=GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector_store=FAISS.from_texts(text_chunks,embedding=embeddings)
    vector_store.save_local("faiss-index")

def get_text_chunks(text):
    '''
    Function creates the chunks out of the texts
    '''
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=10000,chunk_overlap=1000)
    chunks=text_splitter.split_text(text)
    return chunks

def load_vector_store():
    ensure_event_loop()
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    return FAISS.load_local("faiss-index", embeddings,allow_dangerous_deserialization=True)

import google.generativeai as genai

def query_handler(query):
    ensure_event_loop()
    
    # Load vectorstore and perform similarity search
    vectorstore = load_vector_store()
    docs = vectorstore.similarity_search(query, k=3)

    # Combine context from documents
    context = "\n\n".join([doc.page_content for doc in docs])

    # Construct prompt
    prompt_template = """
You are a highly knowledgeable assistant. Use the provided context to answer the question with as much detail and accuracy as possible.

Instructions:
- Based on the query you have to return the things in JSON format only.
- You have to inform the user about whether the claim will get approved or not.
- Estimated amount that can be passed or funded by the insurance company.
- Via which clause you are justifying your statement.
- Short justification. 
- Provide me the Exact section in which the details are there. 


Example - Section D) EXCLUSIONS- STANDARD EXCLUSIONS APPLICABLE TO PART A- DOMESTIC COVER 
UNDER SECTION C) BENEFITS COVERED UNDER THE POLICY

---

Context:
{context}

Question:
{question}

Answer:
    """.strip()

    full_prompt = prompt_template.format(context=context, question=query)

    # Use Gemini 2.5 Flash model
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(full_prompt)

    return response.text

