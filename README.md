# 💡 Lumen — Asistente Técnico RAG para el RETILAP 2026

**Lumen** es un asistente agéntico multi-documento basado en **RAG (Retrieval-Augmented Generation)** diseñado para consultar, interpretar y realizar cálculos normativos sobre el Reglamento Técnico de Iluminación y Alumbrado Público (RETILAP 2026).

A diferencia de un RAG convencional, Lumen opera como un agente con *Tool Calling*: analiza la pregunta del usuario y decide autónomamente si debe realizar una búsqueda semántica filtrada por libro en los documentos oficiales, leer una página exacta, ejecutar fórmulas normativas locales (autonomía fotovoltaica o eficacia luminosa) o consultar fuentes externas en la web, garantizando trazabilidad mediante citas exactas de documento y página.

##  Integrantes

* **\[Edwin Leandro Pinzon Castelblanco\]** 
* **\[Jeison Esteban Peralta Gomez\]**
* **\[Leonardo Andres Lopez Torres3\]**

## 📚 Documentos Usados y Fuentes

El conocimiento base del asistente se construyó a partir de los tres libros oficiales que componen la actualización del reglamento técnico en Colombia:

| Documento en el proyecto | Contenido | Fuente Oficial |
| :--- | :--- | :--- |
| `RETILAP_Libro_1.pdf` | **Libro 1:** ASPECTOS GENERALES. | Ministerio de Minas y Energía de Colombia — Resolución 40286 del 23 de junio de 2026 ([minenergia.gov.co](https://www.minenergia.gov.co/documents/15906/01-Libro-1-RETILAP-2026.pdf)) |
| `RETILAP_Libro_2.pdf` | **Libro 2:** PRODUCTOS OBJETO DEL RETILAP. | Ministerio de Minas y Energía de Colombia — Resolución 40286 del 23 de junio de 2026 ([minenergia.gov.co](https://www.minenergia.gov.co/documents/15907/02-Libro-2-RETILAP-2026.pdf)) |
| `RETILAP_Libro_3.pdf` | **Libro 3:** Requisitos de instalaciones de iluminación y alumbrado público. | Ministerio de Minas y Energía de Colombia — Resolución 40286 del 23 de junio de 2026 ([minenergia.gov.co](https://www.minenergia.gov.co/documents/15908/03-Libro-3-RETILAP-2026.pdf)) |

## 🏗️ Diagrama de la Arquitectura

El sistema opera en dos fases: una etapa de **indexación persistente** de los PDFs y una etapa de **consulta agéntica** orquestada con LangChain y Groq.

```text
====================================================================================
FASE 1: INGESTA Y VECTORIZACIÓN (Offline / --reindex)
====================================================================================
  [PDFs: Libros 1, 2 y 3]
           │
           ▼  PyPDFLoader + Regex (elimina encabezados y pies institucionales)
  [Páginas Limpias + Metadatos (documento, libro, página)]
           │
           ▼  RecursiveCharacterTextSplitter (separador: "\nArtículo ", 1500/150)
  [Fragmentos Semánticos por Artículo]
           │
           ▼  HuggingFaceEmbeddings (Qwen/Qwen3-Embedding-0.6B en CPU)
  [Base Vectorial Persistente: ChromaDB (chroma_retilap_v3/)]

====================================================================================
FASE 2: CONSULTA AGÉNTICA (Tiempo de Ejecución)
====================================================================================
  [Pregunta del Usuario] + [Historial (últimos 4 turnos)]
           │
           ▼
  [Agente LLM: Groq (openai/gpt-oss-120b, temperature=0.0)]
           │
           ├──► 🔍 buscar_en_documentos(consulta, libro)  ──► ChromaDB (Top-K = 6)
           ├──► 📄 leer_pagina(libro, pagina)            ──► Extracción directa pypdf
           ├──► 🧮 calcular_autonomia_fotovoltaica(...)  ──► Ecuación 1 (C·V·DOD / P)
           ├──► 🧮 calcular_eficacia_luminosa(...)       ──► Relación (lm / W)
           └──► 🌐 buscar_en_web(consulta)               ──► Tavily Search (Fallback)
           │
           ▼
  [Respuesta Técnica Estructurada + Sección "Fuentes:" con Libro y Página]
```

## 🛠️ Tools

| Tool | Para qué sirve |
|---|---|
| `buscar_en_documentos` | Búsqueda semántica en los PDFs; opcionalmente solo dentro de un libro. Devuelve fragmentos con documento y página. |
| `buscar_en_web` | Búsqueda en internet con Tavily (`TavilySearch`), solo si los PDFs no tienen la respuesta. |
| `leer_pagina` | Devuelve el texto completo de una página exacta de un libro. |
| `calcular_autonomia_fotovoltaica` (tool propia) | Ecuación 1 del RETILAP: $\text{Autonomía} = \frac{C \cdot V \cdot \text{DOD}}{P}$. |
| `calcular_eficacia_luminosa` (tool propia) | $\text{lm/W}$ a partir de flujo y potencia, para comparar con el mínimo exigido. |

## 📋 Reglas del prompt

1. Documentos primero: Siempre llama antes a buscar_en_documentos; si la pregunta involucra varios libros, hace una búsqueda separada por cada libro.
2.	Búsqueda web condicionada: Si la respuesta no está en los documentos, lo dice explícitamente y solo entonces usa la web (buscar_en_web). No realiza consultas web que no estén relacionadas con el alumbrado público.
3.	Información externa separada: La información obtenida de la web se presenta en una sección aparte titulada "Información externa a los documentos (web)", sin mezclarla con los PDFs.
4.	Fuentes obligatorias: Cada respuesta termina siempre con una sección "Fuentes:" que detalla el documento, las páginas consultadas y las URLs (si se usó la web).
5.	Cero alucinaciones: Si no encuentra la respuesta ni en los documentos ni en la web, lo dice claramente sin inventar datos.
6.	Uso de calculadoras: Para cálculos (autonomía fotovoltaica, eficacia luminosa) usa las herramientas matemáticas; nunca calcula de memoria y pide los datos faltantes al usuario.
7.	Manejo de temas fuera de dominio: Si la pregunta no es de iluminación o RETILAP, consulta los documentos y, si no hay nada, explica amablemente que está fuera de su dominio sin usar la web.
8.	Restricción de lectura directa (Regla 8): No usa la herramienta leer_pagina a menos que el usuario haya especificado claramente el libro y la página; solo cita páginas que aparezcan en los resultados de las herramientas.


## ⚙️ Instalación y ejecución

Requiere Python 3.10 o superior.

```bash
git clone [URL del repositorio]
cd [carpeta del repositorio]
python -m venv venv
# Windows: venv\Scripts\activate      Linux/Mac: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                  # y completa las claves
```

Archivo `.env` (las claves **nunca** se suben al repositorio):

```env
GROQ_API_KEY=tu_clave_de_groq
TAVILY_API_KEY=tu_clave_de_tavily
```

Ejecución (la primera vez indexa los PDFs y puede tardar varios minutos en CPU):

```bash
python asistente_retilap.py            # chat; escribe "salir" para terminar
python asistente_retilap.py --reindex  # reconstruye la base vectorial
```

Para comparar resultados, el archivo trae también la configuración de chunking 600/180: cambia `VERSION = 2` al inicio de `asistente_retilap.py` (cada versión usa su propia base vectorial).

## 💬 Ejemplos de uso

> Pega aquí salidas reales de la consola (con la traza de tools y las citas). Sugeridas:
> una pregunta de un documento, una que cruce libros, una de la tool propia y una de la web.

```text
Pregunta> Una luminaria solar de 30 W tiene batería de 12,8 V y 20 Ah con DOD del 80 %. ¿Cuántas horas de autonomía tiene?

  [TOOL] calcular_autonomia_fotovoltaica
         argumentos: {'capacidad_ah': 20, 'dod': 0.8, 'potencia_w': 30, 'tension_v': 12.8}
         FUENTES: RETILAP Libro 1, págs. 6-7 (Ecuación 1); cálculo local

======================================================================
LUMEN:
======================================================================
La autonomía de la luminaria solar se calcula mediante la Ecuación 1 del RETILAP:

$$\text{Autonomía} = \frac{C \cdot V \cdot \text{DOD}}{P} = \frac{20 \cdot 12.8 \cdot 0.8}{30} = 6.83\text{ h}$$

La luminaria tiene **6.83 horas** de autonomía.

Fuentes: RETILAP Libro 1, págs. 6-7 (Ecuación 1); cálculo local
======================================================================
```

