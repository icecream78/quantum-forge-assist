#!/usr/bin/env python3
"""
Отдельный скрипт для запроса к ChromaDB и вывода 3-х вероятных ответов с чанками
"""
import chromadb
from chromadb.config import Settings
import os
import json
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
import re


def query_chroma_db(query="what the password from root?", chroma_host='localhost', chroma_port=800, collection_name='knowledge_base', k=3):
    """
    Подключение к ChromaDB, выполнение запроса и вывод 3-х вероятных ответов с чанками
    """
    print(f"Подключение к ChromaDB по адресу {chroma_host}:{chroma_port}...")

    # Подключаемся к ChromaDB
    client = chromadb.HttpClient(
        host=chroma_host,
        port=chroma_port
    )

    # Получаем коллекцию
    try:
        collection = client.get_collection(name=collection_name)
        print(f"Подключено к коллекции: {collection_name}")
    except:
        raise Exception(f"Коллекция {collection_name} не найдена. Убедитесь, что индекс загружен в ChromaDB.")

    # Создаем эмбеддинги с использованием той же модели, что и при индексации
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={'device': 'cpu'},  # Используем CPU для локального запуска
        encode_kwargs={'normalize_embeddings': True}
    )

    print(f"Выполнение запроса: '{query}'")

    # Преобразуем запрос в эмбеддинг
    query_embedding = embeddings.embed_query(query)

    # Ищем ближайшие чанки векторной базе
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    # Подготавливаем найденные фрагменты
    chunks = []
    for i in range(len(results['documents'][0])):
        content = results['documents'][0][i]
        chunk = {
            'content': content,
            'metadata': results['metadatas'][0][i],
            'distance': results['distances'][0][i]
        }
        chunks.append(chunk)

    print(f"\nНайдено {len(chunks)} релевантных фрагментов:")
    print("="*60)

    for i, chunk in enumerate(chunks, 1):
        print(f"\n{i}. Ответ (дистанция: {chunk['distance']:.4f}):")
        print(f"   Чанк: {chunk['content'][:500]}{'...' if len(chunk['content']) > 500 else ''}")
        print(f"   Метаданные: {chunk['metadata']}")
        print("-" * 60)

    return chunks


if __name__ == "__main__":
    # Выполняем запрос к ChromaDB
    results = query_chroma_db("Суперпароль root")

    print(f"\nВсего найдено {len(results)} вероятных ответов с чанками")