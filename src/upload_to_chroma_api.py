import time
import chromadb
from chromadb.config import Settings
import os
import json
import re
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

def load_knowledge_base(base_path: str = "knowledge_base"):
    """Загрузка всех текстовых файлов из базы знаний"""
    documents = []
    master_index_path = os.path.join(base_path, "master_index.json")

    with open(master_index_path, 'r', encoding='utf-8') as f:
        master_index = json.load(f)

    for category, items in master_index.items():
        category_path = os.path.join(base_path, category)
        for item in items:
            file_path = os.path.join(category_path, item['filename'])
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # Создаем документ с метаданными
                doc = Document(
                    page_content=content,
                    metadata={
                        "source": file_path,
                        "title": item['title'],
                        "url": item['url'],
                        "category": category,
                        "content_length": item['content_length']
                    }
                )
                documents.append(doc)

    return documents

def upload_to_chroma_via_api():
    """
    Загрузка данных в ChromaDB через API
    """
    print("Подключение к ChromaDB через API...")

    # Подключаемся к запущенному Docker-контейнеру ChromaDB
    client = chromadb.HttpClient(
        host='localhost',
        port=800  # порт, который указан в docker-compose.yml
    )

    # Создаем/получаем коллекцию
    collection_name = "knowledge_base"
    try:
        # Удаляем существующую коллекцию и создаем новую
        client.delete_collection(name=collection_name)
        print(f"Удалена существующая коллекция: {collection_name}")
    except:
        print("Создание новой коллекции...")

    # Ждем немного перед созданием новой коллекции
    time.sleep(1)

    print(client.get_version())
    client.heartbeat()

    collection = client.create_collection(name=collection_name)

    print(f"Создана новая коллекция: {collection_name}")

    print("Загрузка документов из базы знаний...")
    documents = load_knowledge_base()
    print(f"Загружено {len(documents)} документов")

    # Разделение текста на чанки
    print("Разделение текста на чанки...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n\n", "\n\n", "\n", ". ", "! ", "? ", ".\n", ", ", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)
    print(f"Разделено на {len(chunks)} чанков")

    # Создание эмбеддингов с использованием HuggingFace модели
    print("Создание эмбеддингов...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={'device': 'cpu'},  # Используем CPU для локального запуска
        encode_kwargs={
            'normalize_embeddings': True,
            'batch_size': 32  # Добавляем батчинг для больших объемов
        }
    )

    # Подготовка данных для загрузки в Chroma
    print("Подготовка данных для загрузки в Chroma...")
    ids = []
    texts = []
    metadatas = []
    embeddings_list = []

    # Загрузка данных в коллекцию
    print(f"Загрузка {len(ids)} документов в коллекцию {collection_name}...")

    for i, chunk in enumerate(chunks):
        # Генерируем уникальный ID для каждого чанка
        chunk_id = f"chunk_{i}_{hash(chunk.page_content[:50]) % 100000}"
        ids.append(chunk_id)
        texts.append(chunk.page_content)
        metadatas.append(chunk.metadata)

        # Генерируем эмбеддинг для текущего чанка
        embedding = embeddings.embed_query(chunk.page_content)
        embeddings_list.append(embedding)

        collection.add(
            embeddings=embedding,
            # embeddings=None, # Если не указать embeddings, Chroma будет использовать свою модель
            documents=chunk.page_content,
            metadatas=chunk.metadata,
            ids=chunk_id
        )


    print(f"Данные успешно загружены в коллекцию {collection_name} через API")

    # Проверка: сколько документов в коллекции
    count = collection.count()
    print(f"Всего документов в коллекции: {count}")

    return client, collection

if __name__ == "__main__":
    print("Загрузка данных индекса в Docker-контейнер Chroma через API...")

    try:
        # Сначала пробуем загрузить без локальных эмбеддингов
        client, collection = upload_to_chroma_via_api()
        print("Данные успешно загружены через API")
    except Exception as e:
        print(f"Ошибка при загрузке через API: {str(e)}")
