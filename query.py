import config
from ingest import get_embedding_function
from langchain_chroma import Chroma

CHROMA_DIR = getattr(config, 'CHROMA_PATH', getattr(config, 'DB_PATH', getattr(config, 'CHROMA_DIR', 'chroma_db')))

def load_index(persist_directory=config.CHROMA_PERSIST_DIR):
    embed_fn = get_embedding_function()
    return Chroma(persist_directory=persist_directory, embedding_function=embed_fn)

def retrieve(vectordb, query, k=3):
    return vectordb.similarity_search_with_relevance_scores(query, k=k)