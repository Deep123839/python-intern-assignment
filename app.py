import os
from dotenv import load_dotenv
import openai
import faiss

load_dotenv()

openai.api_key = os.getenv("OPENAI_API_KEY")

def load_documents(folder):
    documents = []
    for file in os.listdir(folder):
        if file.endswith(".txt"):
            with open(os.path.join(folder, file), "r", encoding="utf-8") as f:
                documents.append(f.read())
    return documents

def create_embeddings(texts):
    embeddings = []
    for text in texts:
        response = openai.Embedding.create(
            input=text,
            model="text-embedding-ada-002"
        )
        embeddings.append(response["data"][0]["embedding"])
    return embeddings

def build_vector_store(embeddings):
    dimension = len(embeddings[0])
    index = faiss.IndexFlatL2(dimension)
    import numpy as np
    index.add(np.array(embeddings).astype("float32"))
    return index

def search_query(query, index, texts):
    response = openai.Embedding.create(
        input=query,
        model="text-embedding-ada-002"
    )

    query_embedding = response["data"][0]["embedding"]

    import numpy as np
    D, I = index.search(np.array([query_embedding]).astype("float32"), k=1)

    return texts[I[0][0]]

def ask_ai(context, question):
    prompt = f"""
Use the following accounting information to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role":"user","content":prompt}
        ]
    )

    return response["choices"][0]["message"]["content"]

def main():

    print("Loading knowledge base...")

    texts = load_documents("knowledge_base")

    print("Creating embeddings...")

    embeddings = create_embeddings(texts)

    index = build_vector_store(embeddings)

    print("AI Accounting Assistant Ready!")

    while True:
        question = input("\nAsk a question (or type exit): ")

        if question.lower() == "exit":
            break

        context = search_query(question, index, texts)

        answer = ask_ai(context, question)

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()
