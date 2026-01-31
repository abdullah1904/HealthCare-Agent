from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from haystack_integrations.components.embedders.cohere import CohereTextEmbedder
from haystack.utils import Secret
from haystack import Pipeline
from agno.tools import tool
import os
from dotenv import load_dotenv

load_dotenv()

query_embedder = CohereTextEmbedder(
    api_key=Secret.from_token(os.getenv('COHERE_API_KEY')),
    model="embed-english-v3.0"
)

document_store = QdrantDocumentStore(
    url=os.getenv('QDRANT_URL'),
    api_key=Secret.from_token(os.getenv('QDRANT_API_KEY')),
    index="healthcare_agent",
    embedding_dim=1024,
    recreate_index=True,
)

retriever = QdrantEmbeddingRetriever(
    document_store=document_store,
)

pipeline = Pipeline()

pipeline.add_component("query_embedder", query_embedder)
pipeline.add_component("retriever", retriever)

pipeline.connect("query_embedder.embedding", "retriever.query_embedding")

@tool
def medical_knowledge_search(query: str, top_k: int = 5):
    """
    Search for medical knowledge using the Qdrant embedding retriever.

    Args:
        query (str): The search query.
        top_k (int): The number of top results to return.
    Returns:
        List of retrieved documents.
    """
    result = pipeline.run(
        data={
            "query_embedder": {"text": query},
            "retriever": {"top_k": top_k}
        }
    )
    return result['retriever']['documents']