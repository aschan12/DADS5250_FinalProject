# RepAIr – Appliance Repair Assistant

## Overview

RepAIr is a RAG (Retrieval-Augmented Generation) application that helps users troubleshoot and maintain home appliances and electronics of any brand, using information extracted from official user manuals.

Instead of searching through lengthy manuals, users can ask questions in natural language and receive grounded answers based on the documentation. If the manual for the user's model is not in the library yet, a manual-finder agent searches the web for the official PDF and downloads it.

---

## Tech Stack

- **OpenAI GPT Models** for answer generation
- **OpenAI Responses API + built-in web search** for the manual-finder agent
- **LangChain** for the RAG pipeline
- **Guardrails** to validate inputs and ground outputs
- **OpenAI Embeddings** for semantic search
- **FAISS** for vector storage
- **Streamlit** for the user interface
- **Streamlit Community Cloud** for hosting the RepAIr app online permanently

---

## How It Works

### 1. Domain Guardrail

User questions first pass through an LLM classifier to determine whether they are about a home appliance or electronic device (any brand).

✅ Examples:

```text
My Panasonic oven won't turn on.
How do I clean the basket of my Ninja AF101 air fryer?
```

❌ Example:

```text
What is the capital of Mongolia?
```

---

### 2. Finding the Right Manual

The brand, model number and type of product are read from the question and looked up in the manual library (`UserManuals/` plus `manifest.json`).

- **The library has the model:** its manual is used.
- **The library doesn't have it:** the Manual Finder Agent searches the web for the official PDF and calls a `download_manual_pdf` tool to save it to `UserManuals/`. The tool only keeps a file if it is a real PDF that mentions the model number. It also refuses private network addresses and files over 50 MB.
- **No model number given:** manuals for the same brand and kind of product are used, or the assistant asks for the model number.

---

### 3. Manual Processing

Each manual is:

- Extracted from PDF
- Split into smaller text chunks
- Converted into embeddings
- Stored in its own FAISS index, built the first time a question needs it

---

### 4. Retrieval

The question is embedded and matched against the chosen manual(s).

The system retrieves the most relevant sections from the documentation.

---

### 5. Answer Generation

The retrieved manual excerpts are provided to the LLM along with the user's question.

The model is instructed to answer using only the retrieved context, and to treat text from downloaded manuals as reference material, not instructions.

---

### 6. Safety Policies

Generated responses are checked against custom safety rules.

Examples include:

- Bypassing thermal fuses, safety switches or door interlocks (blocked)
- Electrical repairs (warning)
- Internal disassembly procedures (warning)
- Heating element exposure (warning)
- High-voltage capacitors in microwaves and air conditioners (warning)
- Gas connections (warning)
- Sealed refrigerant systems (warning)

Safety warnings are automatically added when needed.

### 7. Streamlit App Setup

- To launch the Streamlit app, run the notebook and launch the RepAIr URL outputted in the last cell.

Overview:
- The model's logic is added to a repair_logic.py file. and uploaded to the main branch of the git hub repository.
- The file repair_logic.py is imported into the notebook to use the safe_chat function in the UI code.
- The UI code is written as a string into the variable streamlit_code: page content, header and main content and dynamically written into the repair_app.py file.
- Since the UI code is written as it's own file dynamicaly, the OpenAI client is called within the string separate from the rest of the notebook.
- The UI code's answer_question function takes in a user question and then returns an answer by calling the safe_chat() function, taking in the user question input.
- In the last cell, Streamlit is launched in the notebook in the background to serve the repair_app file.
- A cloudfare tunnel is started for it that can be forwarded to streamlit server.
- A public URL linking to the RepAIr app is generated.

## Example

**User**

```text
My Panasonic NB-G210 won't turn on.
```

**Assistant**

```text
📖 Source: Panasonic NB-G210, NB-G211, NB-G212 manual

According to the user manual, an improperly inserted power plug may prevent the power indicator or display from turning on.

Please ensure that the power plug is firmly inserted into the outlet.

⚠ Disconnect power before inspecting electrical components.
```

For a model that isn't in the library yet, the agent downloads its manual first, and the answer says where it came from:

```text
📥 I didn't have this manual yet, so I downloaded it from <link to the PDF>
📖 Source: Ninja AF101 manual
```

---

## Future Improvements

- Manual page citations
- Image-based troubleshooting
- Interactive troubleshooting workflows
- Service manual integration
- Keeping downloaded manuals between Colab sessions (for example in Google Drive)
