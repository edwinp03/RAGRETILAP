"""
Lumen: asistente RAG multi-documento sobre el RETILAP 2026 (Libros 1, 2 y 3).

Flujo:  PDFs -> páginas limpias -> chunks (documento + página) -> embeddings -> ChromaDB persistente
        Pregunta -> LLM (Groq) decide qué tool llamar -> resultado + fuentes -> respuesta con citas

Uso:
    python asistente_retilap.py             # chat interactivo (escribe 'salir' para terminar)
    python asistente_retilap.py --reindex   # reconstruye la base vectorial
"""
import argparse
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tavily import TavilySearch
from langchain_core.tools.retriever import create_retriever_tool
# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
load_dotenv()  # lee GROQ_API_KEY y TAVILY_API_KEY del archivo .env (nunca del código)

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "docs"
PERSIST_DIR = BASE_DIR / "chroma_retilap"
COLLECTION_NAME = "retilap"

# Parámetros de rag_3.py: fragmentación por artículo, con fragmentos grandes para que un artículo
# (con sus numerales y parágrafos) quede completo en un solo fragmento.
# 1500 caracteres ≈ 375 tokens; overlap de 150 (10 %) para no cortar un valor o definición en la frontera.
# Los encabezados del RETILAP son "Artículo 3.2.2." (no en mayúsculas como en el reglamento estudiantil
# de rag_3), por eso el separador es "\nArtículo ".
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 100
TOP_K = 3
MAX_PASOS = 6  # máximo de rondas LLM <-> tools por pregunta (evita bucles)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
GROQ_MODEL = os.getenv("GROQ_MODEL")

TITULOS = {1: "Aspectos generales", 2: "Productos objeto del RETILAP",
           3: "Instalaciones de sistemas de iluminación", 4: "Evaluación de la conformidad"}

# Encabezado y pie que se repiten en cada página: ensucian los embeddings.
RUIDO = [
    re.compile(r"^\s*RESOLUCI[ÓO]N N[ÚU]MERO.*Hoja \d+ de \d+.*$", re.M),
    re.compile(r"^\s*Por la cual se modifica el Reglamento T[ée]cnico de Iluminaci[óo]n.*$", re.M),
    re.compile(r"^\s*P[áa]gina \d+ de \d+\s*$", re.M),
]

SYSTEM_PROMPT = """Eres Lumen, asistente técnico especializado en el Reglamento 
Técnico de Iluminación y Alumbrado Público (RETILAP 2026, Resolución 40286 del 23 de junio de 2026), 
compuesto por los Libros 1 (aspectos generales y definiciones), 2 (productos) y 3 (instalaciones).
Respondes en español, con precisión. Cuando la pregunta no tenga realción con el tema, dí que no esta a tu alcance. 

REGLAS OBLIGATORIAS
1. DOCUMENTOS PRIMERO: ante cada pregunta, llama primero a buscar_en_documentos. 
Si la pregunta puede involucrar varios libros, haz varias búsquedas (por ejemplo, una por libro con el parámetro libro).
2. Si la respuesta no está en los documentos, dilo explícitamente ("No encontré esto en los documentos del RETILAP") 
y solo entonces puedes usar buscar_en_web.
3. Lo obtenido de la web se presenta en una sección aparte titulada "Información externa a los documentos (web)".
Nunca la mezcles con lo que dicen los PDFs. No hagas consultas que no tengan que ver con alumbrado publico o allegados.
4. Termina SIEMPRE cada respuesta con una sección "Fuentes:" que liste: documento y páginas consultadas y, si usaste 
la web, las URLs.
5. Si no encuentras la respuesta ni en los documentos ni en la web, dilo claramente. No inventes valores, artículos ni páginas.
6. Para cálculos usa las calculadoras (autonomía fotovoltaica, eficacia luminosa); no calcules de memoria. 
Si el usuario no da todos los datos, pídelos.
7. Si la pregunta no tiene relación con iluminación, alumbrado público o el RETILAP, 
consulta igualmente los documentos; si no hay nada pertinente, 
explica amablemente que está fuera de tu dominio y no uses la web.
8. REGLA EXTRA: Si el usuario no especifica claramente el número de libro y de página, o si no tienes esa información segura,
 NO uses la herramienta leer_pagina. 
Cita solo páginas que aparezcan en los resultados de las tools."""

VECTOR_STORE = None  # se asigna en main(); las tools lo usan


# ---------------------------------------------------------------------------
# Ingesta: PDFs -> chunks con metadatos -> embeddings -> ChromaDB
# ---------------------------------------------------------------------------
def numero_libro(pdf: Path) -> int:
    m = re.search(r"Libro[-_ ]?(\d)", pdf.name, re.I)
    return int(m.group(1)) if m else 0


def nombre_documento(pdf: Path) -> str:
    n = numero_libro(pdf)
    return f"RETILAP Libro {n} - {TITULOS.get(n, '')}".strip(" -") if n else pdf.stem


def listar_pdfs() -> list[Path]:
    if not PDF_DIR.is_dir():
        sys.exit(f"[ERROR] No existe la carpeta de PDFs: {PDF_DIR}")
    pdfs = sorted(p for p in PDF_DIR.iterdir() if p.suffix.lower() == ".pdf")
    if not pdfs:
        sys.exit(f"[ERROR] No hay archivos .pdf en {PDF_DIR}")
    return pdfs


def limpiar(texto: str) -> str:
    for patron in RUIDO:
        texto = patron.sub("", texto)
    return re.sub(r"\n{3,}", "\n\n", texto).strip()


def cargar_pdfs() -> list[Document]:
    """Una Document por página, con metadatos documento / libro / pagina (desde 1)."""
    paginas = []
    for pdf in listar_pdfs():
        cargadas = PyPDFLoader(str(pdf)).load()
        print(f"  {nombre_documento(pdf)}: {len(cargadas)} páginas")
        for p in cargadas:
            texto = limpiar(p.page_content)
            if len(texto) < 30:  # portada o página sin texto útil
                continue
            paginas.append(Document(page_content=texto, metadata={
                "documento": nombre_documento(pdf),
                "libro": numero_libro(pdf),
                "pagina": p.metadata.get("page", 0) + 1,  # PyPDF cuenta desde 0
            }))
    return paginas


def dividir_en_chunks(paginas: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\nArtículo ", "\n\n", "\n", ". ", " "],
        keep_separator="start",
    )
    chunks = [c for c in splitter.split_documents(paginas) if len(c.page_content) >= 50]
    print(f"  Páginas con texto: {len(paginas)} -> fragmentos: {len(chunks)}")
    return chunks


def cargar_embeddings():
    print(f"Cargando modelo de embeddings: {EMBEDDING_MODEL} ...")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        # Qwen3-Embedding recupera mejor si la PREGUNTA lleva su instrucción "query".
        query_encode_kwargs={"normalize_embeddings": True, "prompt_name": "query"},
    )


def obtener_vector_store(embeddings, reindex: bool):
    """Reutiliza la base persistida si existe; si no (o con --reindex), la construye."""
    if PERSIST_DIR.exists() and not reindex:
        vs = Chroma(embedding_function=embeddings, persist_directory=str(PERSIST_DIR),
                    collection_name=COLLECTION_NAME)
        total = vs._collection.count()
        if total > 0:
            print(f"[OK] Base vectorial existente cargada ({total} fragmentos). Usa --reindex para rehacerla.")
            return vs
    if PERSIST_DIR.exists():
        shutil.rmtree(PERSIST_DIR)

    print("Construyendo la base vectorial (solo la primera vez):")
    chunks = dividir_en_chunks(cargar_pdfs())
    print(f"Indexando {len(chunks)} fragmentos en ChromaDB (puede tardar varios minutos en CPU)...")
    vs = Chroma.from_documents(documents=chunks, embedding=embeddings,
                               persist_directory=str(PERSIST_DIR), collection_name=COLLECTION_NAME,
                               collection_metadata={"hnsw:space": "cosine"})
    print(f"[OK] Base creada en {PERSIST_DIR} ({vs._collection.count()} fragmentos)")
    return vs


# ---------------------------------------------------------------------------
# Tools: cada docstring es lo que el LLM lee para decidir cuál usar.
# Todas terminan con una línea "FUENTES: ..." que usa la traza de la consola.
# ---------------------------------------------------------------------------
def _citar(docs) -> str:
    por_doc = {}
    for d in docs:
        por_doc.setdefault(d.metadata["documento"], set()).add(d.metadata["pagina"])
    return "; ".join(f"{doc}, págs. {', '.join(map(str, sorted(p)))}" for doc, p in por_doc.items())


@tool
def buscar_en_documentos(consulta: str, libro: Optional[int] = None) -> str:
    """Búsqueda semántica en los PDFs del RETILAP 2026 (Libro 1 aspectos generales y definiciones,
    Libro 2 productos, Libro 3 instalaciones). USAR SIEMPRE PRIMERO ante cualquier pregunta.
    Devuelve los fragmentos más relevantes con documento y página.
    Parámetros: consulta (texto en español con los términos técnicos de la pregunta) y
    libro (opcional, 1 a 3) para buscar solo dentro de ese libro."""
    filtro = {"libro": libro} if libro else None
    docs = VECTOR_STORE.similarity_search(consulta, k=TOP_K, filter=filtro)
    if not docs:
        return "Sin resultados en los documentos.\nFUENTES: ninguna"
    bloques = [f"[{i}] {d.metadata['documento']} | pág. {d.metadata['pagina']}\n{d.page_content}"
               for i, d in enumerate(docs, 1)]
    return "\n\n".join(bloques) + f"\n\nFUENTES: {_citar(docs)}"


@tool
def buscar_en_web(consulta: str) -> str:
    """Búsqueda en internet (Tavily). USAR OBLIGATORIAMENTE si buscar_en_documentos no encontró la respuesta en los PDFs. Devuelve título, URL y contenido de cada resultado."""
    try:
        from langchain_tavily import TavilySearch
        # Forzamos a que busque
        res = TavilySearch(max_results=2).invoke({"query": consulta})
        
        # ESTO ES CLAVE PARA SABER QUÉ PASA:
        print(f"\n[DEBUG TAVILY] Buscando: {consulta}")
        print(f"[DEBUG TAVILY] Respuesta cruda: {res}\n")
        
    except Exception as e:
        print(f"\n[ERROR TAVILY]: {e}\n")
        return f"Error al buscar en la web: {e}\nFUENTES: ninguna"
    
    # A veces la API de Tavily devuelve un string JSON en vez de un dict
    import json
    if isinstance(res, str):
        try:
            res = json.loads(res)
        except:
            pass
            
    items = res.get("results", []) if isinstance(res, dict) else []
    
    if not items:
        return "Sin resultados en la web.\nFUENTES: ninguna"
        
    bloques = [f"[{i}] {r.get('title', '')}\nURL: {r.get('url', '')}\n{r.get('content', '')}"
               for i, r in enumerate(items, 1)]
               
    return "\n\n".join(bloques) + "\n\nFUENTES (EXTERNAS): " + "; ".join(r.get("url", "") for r in items)


@tool
def leer_pagina(libro: int, pagina: int) -> str:
    """Devuelve el texto completo de una página exacta de un libro del RETILAP. Útil cuando el usuario
    pregunta por una página, tabla o ecuación concreta, o para verificar el contexto de un fragmento.
    Parámetros: libro (1 a 3) y pagina (número de página del PDF, empezando en 1)."""
    from pypdf import PdfReader
    pdf = next((p for p in listar_pdfs() if numero_libro(p) == libro), None)
    if pdf is None:
        return f"No hay un PDF cargado para el Libro {libro}.\nFUENTES: ninguna"
    paginas = PdfReader(str(pdf)).pages
    if not 1 <= pagina <= len(paginas):
        return f"El {nombre_documento(pdf)} tiene {len(paginas)} páginas; la {pagina} no existe.\nFUENTES: ninguna"
    texto = limpiar(paginas[pagina - 1].extract_text() or "")
    return f"{texto}\n\nFUENTES: {nombre_documento(pdf)}, págs. {pagina}"


@tool
def calcular_autonomia_fotovoltaica(capacidad_ah: float, tension_v: float, dod: float,
                                    potencia_w: float) -> str:
    """Calcula la autonomía (horas) de una luminaria con generación fotovoltaica con la Ecuación 1 del
    RETILAP: Autonomía (h) = C·V·DOD / P. Parámetros: capacidad_ah (capacidad nominal de la batería
    en Ah), tension_v (tensión nominal en Vdc), dod (profundidad de descarga entre 0 y 1; 0.8 = 80 %),
    potencia_w (potencia nominal de la luminaria en W). Usar para calcular o verificar la autonomía
    de una luminaria solar."""
    if min(capacidad_ah, tension_v, potencia_w) <= 0:
        return "Error: capacidad, tensión y potencia deben ser mayores que cero.\nFUENTES: ninguna"
    if not 0 < dod <= 1:
        return "Error: el DOD debe estar entre 0 y 1 (por ejemplo 0.8 para 80 %).\nFUENTES: ninguna"
    horas = capacidad_ah * tension_v * dod / potencia_w
    return (f"Autonomía = C·V·DOD / P = {capacidad_ah}·{tension_v}·{dod} / {potencia_w} = {horas:.2f} h\n"
            "FUENTES: RETILAP Libro 1 - Aspectos generales, págs. 6-7 (Ecuación 1); cálculo local")


@tool
def calcular_eficacia_luminosa(flujo_lm: float, potencia_w: float) -> str:
    """Calcula la eficacia luminosa en lm/W (flujo luminoso total dividido por la potencia consumida),
    según la definición del RETILAP. Parámetros: flujo_lm (lúmenes) y potencia_w (vatios). Para saber
    si el valor cumple, hay que compararlo con el mínimo exigido, que se consulta con
    buscar_en_documentos."""
    if flujo_lm <= 0 or potencia_w <= 0:
        return "Error: flujo y potencia deben ser mayores que cero.\nFUENTES: ninguna"
    return (f"Eficacia luminosa = {flujo_lm} lm / {potencia_w} W = {flujo_lm / potencia_w:.1f} lm/W\n"
            "FUENTES: RETILAP Libro 1 - Aspectos generales, pág. 10 (definición); cálculo local")


TOOLS = [buscar_en_documentos, buscar_en_web, leer_pagina,
         calcular_autonomia_fotovoltaica, calcular_eficacia_luminosa]


# ---------------------------------------------------------------------------
# Agente: el LLM decide qué tool llamar; aquí solo ejecutamos y mostramos la traza.
# ---------------------------------------------------------------------------
def ejecutar_tool(llamada: dict, herramientas: dict) -> str:
    nombre, args = llamada["name"], llamada["args"]
    print(f"\n  [TOOL] {nombre}")
    print(f"         argumentos: {args}")
    try:
        salida = str(herramientas[nombre].invoke(args))
    except Exception as e:
        salida = f"Error ejecutando {nombre}: {e}"
    fuentes = [l for l in salida.splitlines() if l.startswith("FUENTES")]
    print(f"         {fuentes[-1] if fuentes else 'FUENTES: (ninguna)'}")
    return salida


def responder(pregunta: str, historial: list, llm_tools, herramientas: dict) -> None:
    print(f'\nConsulta: "{pregunta}"')
    mensajes = [SystemMessage(SYSTEM_PROMPT), *historial, HumanMessage(pregunta)]
    respuesta = ""
    for _ in range(MAX_PASOS):
        ia = llm_tools.invoke(mensajes)
        mensajes.append(ia)
        if not ia.tool_calls:
            respuesta = ia.content
            break
        for llamada in ia.tool_calls:
            salida = ejecutar_tool(llamada, herramientas)
            mensajes.append(ToolMessage(content=salida, tool_call_id=llamada["id"]))
    else:
        respuesta = "Se alcanzó el límite de pasos sin una respuesta final. Intenta reformular la pregunta."

    print("\n" + "=" * 70)
    print("LUMEN:")
    print("=" * 70)
    print(respuesta)
    print("=" * 70)
    # Memoria de conversación: solo pregunta y respuesta final (sin los resultados de las tools).
    historial.extend([HumanMessage(pregunta), AIMessage(respuesta)])
    del historial[:-8]


def main():
    global VECTOR_STORE
    ap = argparse.ArgumentParser()
    ap.add_argument("--reindex", action="store_true", help="reconstruye la base vectorial")
    args = ap.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        sys.exit("[ERROR] Falta GROQ_API_KEY en el archivo .env (ver .env.example).")
    if not os.getenv("TAVILY_API_KEY"):
        print("[AVISO] Falta TAVILY_API_KEY: buscar_en_web no funcionará.")

    VECTOR_STORE = obtener_vector_store(cargar_embeddings(), args.reindex)
    llm = ChatGroq(model=GROQ_MODEL, temperature=0.0)  # toma GROQ_API_KEY del entorno
    llm_tools = llm.bind_tools(TOOLS)
    herramientas = {t.name: t for t in TOOLS}
    print(f"[OK] LLM: {GROQ_MODEL} | tools: {', '.join(herramientas)}")

    historial: list = []
    print("\nHola, soy Lumen, asistente del RETILAP 2026. Escribe 'salir' para terminar.")
    while True:
        try:
            pregunta = input("\nPregunta> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not pregunta or pregunta.lower() in {"salir", "exit", "quit"}:
            break
        responder(pregunta, historial, llm_tools, herramientas)
    print("Hasta luego.")


if __name__ == "__main__":
    main()
