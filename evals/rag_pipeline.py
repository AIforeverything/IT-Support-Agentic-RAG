from app.rag.vectorstore import rerank_documents
from evals.llm_generator import generate
from app.core.config import get_settings

settings = get_settings()


def rag_pipeline(query: str) -> str:
    """This is RAG pipeline"""
    retrieved_chunks = rerank_documents(query=query, top_n=settings.TOP_N_RANKED)
    context = [d.page_content for d in retrieved_chunks]
    return generate(query=query, context=context)


if __name__ == "__main__":
    query = "leave policy of novacore"
    print("\n RAG_Pipeline: \n", rag_pipeline(query))
