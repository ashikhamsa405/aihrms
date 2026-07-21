from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores.azuresearch import AzureSearch
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

PROMPT_TEMPLATE = """You are an HR policy assistant. Answer the employee's question using ONLY the policy context below.
If the context doesn't contain the answer, say you don't have that information instead of guessing.

Context:
{context}

Question: {question}

Answer:"""


def load_policy_documents():
    """Load the company policy PDF and split it into retrievable chunks."""
    pages = PyPDFLoader(str(settings.policies_pdf_path)).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(pages)


def get_embeddings():
    """Build the Azure OpenAI embeddings client used to vectorize text."""
    return AzureOpenAIEmbeddings(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=settings.azure_openai_embedding_deployment,
    )


def get_llm():
    """Build the Azure OpenAI chat client used to generate answers."""
    return AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        azure_deployment=settings.azure_openai_chat_deployment,
        temperature=1,
    )


def get_vector_store():
    """Connect to the Azure AI Search index used to store/retrieve policy chunks."""
    return AzureSearch(
        azure_search_endpoint=settings.azure_search_endpoint,
        azure_search_key=settings.azure_search_api_key,
        index_name=settings.azure_search_index_name,
        embedding_function=get_embeddings().embed_query,
    )


def get_qa_chain():
    """Assemble the retrieval-augmented QA chain over the policy vector store."""
    vector_store = get_vector_store()
    prompt = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=['context', 'question'])
    return RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type='stuff',
        retriever=vector_store.as_retriever(k=4),
        chain_type_kwargs={'prompt': prompt},
        return_source_documents=True,
    )


def ask(question: str):
    """Answer an employee's question and return it with the supporting source documents."""
    result = get_qa_chain().invoke({'query': question})
    return result['result'], result.get('source_documents', [])
