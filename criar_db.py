# Carregar variáveis de ambiente
from dotenv import load_dotenv
# Ferramenta do LangChain para carregar documentos PDF
from langchain_community.document_loaders import PyPDFDirectoryLoader
# Ferramenta do LangChain para dividir textos em pedaços menores
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Ferramenta do LangChain para criar um banco de dados vetorial
from langchain_chroma.vectorstores import Chroma
# Ferramenta do LangChain para fazer embeddings(representacoes vetoriais)
from langchain_openai.embeddings import OpenAIEmbeddings




load_dotenv()
"""Função principal para criar o banco de dados vetorial.
Carrega documentos, cria chunks e vetoriza-os."""
def criar_db():
    documentos = carregar_documentos()
    chunks = criar_chunks(documentos)
    vetorizar_chunks(chunks)
    
"""Função para carregar documentos PDF de um diretório específico usando
PyPDFDirectoryLoader do LangChain_community.document_loaders."""
def carregar_documentos():
    carregador = PyPDFDirectoryLoader("docs", glob="*.pdf")
    documentos = carregador.load()
    return documentos

"""Função para dividir os documentos carregados em pedaços menores usando
RecursiveCharacterTextSplitter do LangChain_text_splitters."""
def criar_chunks(documentos):
    separador_documentos = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        add_start_index=True,
    )
    chunks = separador_documentos.split_documents(documentos)
    print(len(chunks))
    return chunks

"""Função para vetorizar os pedaços criados usando Chroma do LangChain_chroma.vectorstores
e OpenAIEmbeddings do LangChain_openai.embeddings."""
def vetorizar_chunks(chunks):
    db = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory="db")
    print('Banco de dados criado com sucesso!')

criar_db()