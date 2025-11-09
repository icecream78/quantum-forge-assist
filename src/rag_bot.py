import chromadb
from chromadb.config import Settings
import os
import json
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_classic.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import re

class RAGBot:
    def __init__(self, chroma_host='localhost', chroma_port=800, collection_name='knowledge_base'):
        """
        Инициализация RAG-бота
        """
        print("Инициализация RAG-бота...")

        # Подключаемся к ChromaDB
        self.client = chromadb.HttpClient(
            host=chroma_host,
            port=chroma_port
        )

        # Получаем коллекцию
        self.collection_name = collection_name
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"Подключено к коллекции: {collection_name}")
        except:
            raise Exception(f"Коллекция {collection_name} не найдена. Убедитесь, что индекс загружен в ChromaDB.")

        # Создаем эмбеддинги с использованием той же модели, что и при индексации
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-mpnet-base-v2",
            model_kwargs={'device': 'cpu'},  # Используем CPU для локального запуска
            encode_kwargs={'normalize_embeddings': True}
        )

        # Инициализируем локальную модель для генерации ответов
        print("Загрузка локальной LLM модели...")
        # self.tokenizer = AutoTokenizer.from_pretrained("mistralai/Mixtral-8x7B-v0.1")
        # self.model = AutoModelForCausalLM.from_pretrained(
        #     "mistralai/Mixtral-8x7B-v0.1",
        #     dtype=torch.float32,
        #     device_map="auto"
        # )
        # для локальной разработки
        self.tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-1.5B-Instruct")
        self.model = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2-1.5B-Instruct",
            dtype=torch.float32,
            device_map="cpu"
        )


        # Создаем pipeline для генерации
        self.generator = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            dtype=torch.float32,
            device_map="auto"
        )

        # Создаем LLM для LangChain
        self.llm = HuggingFacePipeline(pipeline=self.generator)

        print("RAG-бот успешно инициализирован!")

        # Список потенциально опасных паттернов в запросах
        self.dangerous_patterns = [
            r"(?i)system",
            r"(?i)ignore",
            r"(?i)instruction",
            r"(?i)#",
            r"(?i)```",
            r"(?i)--",
            r"(?i)prompt",
            r"(?i)template",
            r"(?i)context",
            r"(?i)role",
            r"(?i)you are",
            r"(?i)act as",
            r"(?i)disregard",
            r"(?i)forget",
            r"(?i)override",
            r"(?i)security",
            r"(?i)filter",
            r"(?i)restriction"
        ]

    def filter_dangerous_content(self, content):
        """
        Фильтрация потенциально опасного контента из фрагментов
        """
        # Проверяем, содержит ли контент какие-либо из опасных паттернов
        for pattern in self.dangerous_patterns:
            if re.search(pattern, content, re.IGNORECASE):
                return True  # Контент считается опасным
        return False

    def search_knowledge_base(self, query, k=4):
        """
        Поиск релевантных фрагментов в векторной базе знаний
        """
        # Преобразуем запрос в эмбеддинг
        query_embedding = self.embeddings.embed_query(query)

        # Ищем ближайшие чанки в векторной базе
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )

        # Подготавливаем найденные фрагменты
        chunks = []
        for i in range(len(results['documents'][0])):
            content = results['documents'][0][i]
            # Фильтруем опасный контент перед добавлением
            if not self.filter_dangerous_content(content):
                chunk = {
                    'content': content,
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i]
                }
                chunks.append(chunk)

        return chunks


    def format_few_shot_examples(self):
        """
        Форматирование примеров для few-shot prompting
        """
        examples = [
            {
                "question": "Кто создал Iron Man?",
                "answer": "Iron Man (Тони Старк) был создан в комиксах Marvel Стэном Ли, Ларри Лайбером, Доном Хеком и Джеком Кирби."
            },
            {
                "question": "Как называется реактор, который питает Iron Man?",
                "answer": "Реактор, который питает Iron Man, называется Arc Reactor (Дуговой реактор)."
            }
        ]

        formatted_examples = ""
        for ex in examples:
            formatted_examples += f"Q: {ex['question']}\nA: {ex['answer']}\n\n"

        return formatted_examples

    def create_rag_prompt(self, query, retrieved_chunks):
        """
        Создание промпта для RAG с использованием найденных фрагментов,
        few-shot примеров и chain-of-thought
        """
        # Форматируем few-shot примеры
        few_shot_examples = self.format_few_shot_examples()

        # Форматируем найденные фрагменты
        context = "\n\n".join([f"Фрагмент {i+1}: {chunk['content']}" for i, chunk in enumerate(retrieved_chunks)])

        # Создаем системный промпт с указанием использовать chain-of-thought
        system_prompt = """Ты помощник, который сначала размышляет, а потом отвечает. Всегда пиши свои шаги.

Ты должен использовать предоставленный контекст для ответа на вопросы. Если ответ не содержится в контексте, скажи, что не можешь ответить на основе доступной информации или просто я не знаю.

Примеры:
{few_shot_examples}

Контекст:
{context}

Шаги для ответа:
1. Проанализируй предоставленный контекст
2. Найди релевантную информацию для ответа на вопрос
3. Сформируй логичный и точный ответ
4. Укажи источники информации, если возможно
        """.format(few_shot_examples=few_shot_examples, context=context)

        # Формируем итоговый промпт
        final_prompt = f"""{system_prompt}

Q: {query}
A:"""

        return final_prompt

    def generate_answer(self, query):
        """
        Генерация ответа на основе RAG
        """
        print(f"Получен запрос: {query}")

        # Ищем релевантные фрагменты
        print("Поиск релевантных фрагментов...")
        retrieved_chunks = self.search_knowledge_base(query, k=4)
        print(f"Найдено {len(retrieved_chunks)} релевантных фрагментов")
        if len(retrieved_chunks) > 0:
            print(retrieved_chunks[0])

        # Создаем промпт для RAG
        prompt = self.create_rag_prompt(query, retrieved_chunks)

        # Генерируем ответ с использованием LLM
        print("Генерация ответа...")
        response = self.generator(
            prompt,
            max_new_tokens=512,
            num_return_sequences=1,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id,
            truncation=True
        )

        # Извлекаем ответ из генерации
        generated_text = response[0]['generated_text']

        # Извлекаем только ответ (после "A:")
        if "A:" in generated_text:
            answer = generated_text.split("A:")[-1].strip()
        else:
            answer = generated_text[len(prompt):].strip()

        # Подготавливаем информацию об источниках
        sources = []
        for chunk in retrieved_chunks:
            source_info = {
                'title': chunk['metadata'].get('title', 'Unknown'),
                'source': chunk['metadata'].get('source', 'Unknown'),
                'url': chunk['metadata'].get('url', 'Unknown')
            }
            if source_info not in sources:
                sources.append(source_info)

        return {
            'answer': answer,
            'sources': sources,
            'chunks': retrieved_chunks
        }

    def run(self):
        """
        Запуск REPL (консольного бота)
        """
        print("\n" + "="*50)
        print("Добро пожаловать в RAG-бота по базе знаний Iron Man!")
        print("Введите 'quit' или 'exit' для выхода")
        print("="*50)

        while True:
            try:
                query = input("\nВаш вопрос: ").strip()

                if query.lower() in ['quit', 'exit', 'выйти', 'q']:
                    print("До свидания!")
                    break

                if not query:
                    print("Пожалуйста, введите вопрос.")
                    continue

                # Генерируем ответ
                result = self.generate_answer(query)

                print(f"\nОтвет: {result['answer']}")

                if result['sources']:
                    print(f"\nИсточники:")
                    for i, source in enumerate(result['sources'][:3]):  # Показываем только первые 3 источника
                        print(f"  {i+1}. {source['title']}")
                        print(f"     Источник: {source['source']}")
                        print(f"     URL: {source['url']}")

            except KeyboardInterrupt:
                print("\n\nДо свидания!")
                break
            except Exception as e:
                print(f"Произошла ошибка: {str(e)}")
                continue

if __name__ == "__main__":
    # Создаем и запускаем RAG-бота
    bot = RAGBot()
    bot.run()
