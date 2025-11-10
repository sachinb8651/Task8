
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import FakeEmbeddings
from langchain_community.llms.fake import FakeListLLM

def load_file(file_path):
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    text_splitter= CharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    docs=text_splitter.split_documents(documents)
    return docs

def vectorstore(docs):
    embeddings = FakeEmbeddings(size=128)
    store = FAISS.from_documents(docs, embeddings)
    store.save_local("faiss_index")

def qa(query):
    embeddings = FakeEmbeddings(size=128)
    vectorstore = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    docs = vectorstore.similarity_search(query, k=3)
    context = " ".join(" ".join([d.page_content for d in docs]).split())
    prompt = f"""
    Use the context below to answer the question the.
    <context>{context}</context>
    Question: {query}"""
    llm = FakeListLLM(responses=[context[:300]])
    return llm.generate([{"role": "user", "content": prompt}]).generations[0][0].text


print(" knowledge base created...")
docs = load_file("data/file_1.txt")
vectorstore(docs)
print("\nask question")
q = input("\n Question:  ")
answer = qa(q)
print("Answer:", answer)



