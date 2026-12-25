import os
from typing import List

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
load_dotenv()
groq_api_key=os.environ['GROQ_API_KEY']

def format_context(docs: List[Document]) -> str:
    """Combine retrieved chunks into one string with source citations."""
    formatted_chunks = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        formatted_chunks.append(f"[Source {i}: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted_chunks)


def generate_answer(
    question: str,
    docs: List[Document],
    model: str = "openai/gpt-oss-20b",
    temperature: float = 0.1,
) -> str:
    """Send retrieved context + question to Groq LLM and return the answer."""
    prompt = ChatPromptTemplate.from_template("""
    Answer the questions based on the provided context only.
    Please provide the most accurate response based on the question
    if not sure then say i dont know the answer.
    {context}
    Questions:{input}

    """)
    llm = ChatGroq(groq_api_key=groq_api_key,
             model=model,
             temperature= temperature)
    chain = prompt | llm
    response = chain.invoke(
        {
            "context": format_context(docs),
            "input": question,
        }
    )
    return response.content