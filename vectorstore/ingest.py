# from data.load_data import get_dataset
# from vectorstore.pinecone_setup import pc, spec, embeddings
# import time
# from tqdm.auto import tqdm
# def run_ingestion():
#     dataset = get_dataset()
#     data = dataset.to_pandas().iloc[:10000]
#     dims = len(embeddings.embed_query("test"))
#     index_name = "research-agent"
#     if index_name not in pc.list_indexes().names():
#         pc.create_index(
#             index_name,
#             dimension=dims,
#             metric="dotproduct",
#             spec=spec
#         )
#         while not pc.describe_index(index_name).status["ready"]:
#             time.sleep(1)
#     index = pc.Index(index_name)
#     batch_size = 128
#     for i in tqdm(range(0, len(data), batch_size)):
#         i_end = min(len(data), i+batch_size)
#         batch = data[i:i_end].to_dict(orient="records")
#         # get batch of data
#         metadata = [{
#             "title": r["title"],
#             "content": r["content"],
#             "arxiv_id": r["arxiv_id"],
#             "references": r["references"].tolist()
#         } for r in batch]
#         # generate unique ids for each chunk
#         ids = [r["id"] for r in batch]
#         # get text content to embed
#         content = [r["content"] for r in batch]
#         # embed text
#         embeds = embeddings.embed_documents(content)
#         # add to Pinecone
#         index.upsert(vectors=zip(ids, embeds, metadata))

# if __name__ == "__main__":
#     run_ingestion()

from pinecone import Pinecone, ServerlessSpec
import os
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "research-agent"
if index_name not in pc.list_indexes().names():
    pc.create_index(
        name=index_name,dimension=384,metric="cosine",spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )
print("Index ready")