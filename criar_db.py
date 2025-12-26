# Carregar variáveis de ambiente
from dotenv import load_dotenv
import re

# Loader de PDF
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Vector Store
from langchain_chroma.vectorstores import Chroma

# Embeddings
from langchain_openai.embeddings import OpenAIEmbeddings


load_dotenv()


def limpar_texto(texto: str) -> str:
    """Remove caracteres estranhos e normaliza espaços."""
    texto = texto.replace('\x7f', ' ')
    texto = re.sub(r'\s+', ' ', texto)
    return texto.strip()


def criar_db():
    documentos = carregar_documentos()
    chunks = criar_chunks(documentos)
    vetorizar_chunks(chunks)


def carregar_documentos():
    carregador = PyPDFDirectoryLoader("docs", glob="*.pdf")
    documentos = carregador.load()

    # Limpeza de texto (CRÍTICO)
    for doc in documentos:
        doc.page_content = limpar_texto(doc.page_content)

    return documentos


def criar_chunks(documentos):
    separador = RecursiveCharacterTextSplitter(
        separators=[
            "\n■ ",
            "\n■■ ",
            "\n\n",
            "\n",
            " "
        ],
        chunk_size=900,
        chunk_overlap=150,
        length_function=len,
        add_start_index=True,
    )

    chunks = separador.split_documents(documentos)
    print(f"Total de chunks criados: {len(chunks)}")
    return chunks


def vetorizar_chunks(chunks):
    Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(),
        persist_directory="db"
    )
    print("Banco de dados vetorial criado com sucesso!")


if __name__ == "__main__":
    criar_db()
