from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_openai.chat_models import ChatOpenAI
from langchain_core.prompts import PromptTemplate


load_dotenv()

# Prompt PROFISSIONAL para RAG
prompt_template = PromptTemplate(
    input_variables=["contexto", "pergunta"],
    template="""
Você é um assistente técnico especializado.
Responda APENAS com base no contexto fornecido.
Se a informação não estiver no contexto, diga claramente que não foi encontrada.

Contexto:
{contexto}

Pergunta:
{pergunta}

Resposta:
"""
)

# Inicializar LLM
llm = ChatOpenAI(temperature=0)

# Carregar banco vetorial
db = Chroma(
    persist_directory="db",
    embedding_function=OpenAIEmbeddings()
)

# Criar retriever (MUITO IMPORTANTE)
retriever = db.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

while True:
    pergunta = input("\nDigite sua pergunta (ou 'sair'): ")
    if pergunta.lower() == "sair":
        break

    documentos = retriever.invoke(pergunta)

    if not documentos:
        print("Não encontrei informações na base de dados.")
        continue

    contexto = "\n\n".join([doc.page_content for doc in documentos])

    prompt = prompt_template.format(
        contexto=contexto,
        pergunta=pergunta
    )

    resposta = llm.invoke(prompt)

    print("\nResposta:")
    print(resposta.content)
