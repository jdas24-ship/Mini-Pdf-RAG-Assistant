from dotenv import load_dotenv #implicitly bring os 
from fastapi import FastAPI #backend
from pydantic import BaseModel , Field #validation 

from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnablePassthrough
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

#fastapi object
app=FastAPI(
    title="simple rag with fastapi",
    description="basic pdf rag pipeline exposed via rest api"
) 

class QueryRequest(BaseModel):
    question:str=Field(...,min_length=2,description="user query")

class AnswerResponse(BaseModel):
    status:str
    result:str

PDF_path="data/sample.pdf"

loader=PyPDFLoader(PDF_path)
docs=loader.load()

splitter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks=splitter.split_documents(docs)
embeddings=GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore=InMemoryVectorStore.from_documents(chunks,embedding=embeddings)
Retriever=vectorstore.as_retriever(search_kwargs={"k":2})

model=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",temperature=0)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs )

Prompt=ChatPromptTemplate.from_messages([
    ("system","generate response based on the given context only"),
    ("human","Context: {context} \n\n , question {question}"),
])

Parser=StrOutputParser()
rag_chain={
    "question":RunnablePassthrough(),
    "context":Retriever|format_docs
}|Prompt|model|Parser

#query=input("input your query")

#response=rag_chain.invoke(query)




#end point register

@app.post("/ask", response_model=AnswerResponse)
def ask_question(req:QueryRequest):
    answer=rag_chain.invoke(req.question)
    return AnswerResponse(status="success 200", result=answer)   #FastAPI automatically generates and serves Swagger UI at /docs from your routes, Python type hints, and Pydantic models—you don't have to write HTML or frontend code for it

#query = input("Input your query: ")
#print(rag_chain.invoke(query))