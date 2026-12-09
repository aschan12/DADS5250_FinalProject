# Panasonic Repair Assistant

## Overview

Panasonic Repair Assistant is a RAG (Retrieval-Augmented Generation) application that helps users troubleshoot and maintain Panasonic products using information extracted from official user manuals.

Instead of searching through lengthy manuals, users can ask questions in natural language and receive grounded answers based on the documentation.

---

## Tech Stack

- **OpenAI GPT Models** for answer generation
- **LangChain** for the RAG pipeline
- **Guardrails** to validate inputs and ground outputs
- **OpenAI Embeddings** for semantic search
- **FAISS** for vector storage
- **Streamlit** for the user interface

---

## How It Works

### 1. Manual Processing

The Panasonic user manual is:

- Extracted from PDF
- Split into smaller text chunks
- Converted into embeddings
- Stored in FAISS

---

### 2. Domain Guardrail

User questions first pass through an LLM classifier to determine whether they are related to Panasonic product support.

✅ Example:

```text
My Panasonic oven won't turn on.
```

❌ Example:

```text
What is the capital of Mongolia?
```

---

### 3. Retrieval

The question is embedded and matched against the manual database.

The system retrieves the most relevant sections from the documentation.

---

### 4. Answer Generation

The retrieved manual excerpts are provided to the LLM along with the user's question.

The model is instructed to answer using only the retrieved context.

---

### 5. Safety Policies

Generated responses are checked against custom safety rules.

Examples include:

- Bypassing thermal fuses or safety switches (blocked)
- Electrical repairs (warning)
- Internal disassembly procedures (warning)
- Heating element exposure (warning)

Safety warnings are automatically added when needed.

---

## Example

**User**

```text
My Panasonic NB-G210 won't turn on.
```

**Assistant**

```text
According to the user manual, an improperly inserted power plug may prevent the power indicator or display from turning on.

Please ensure that the power plug is firmly inserted into the outlet.

⚠ Disconnect power before inspecting electrical components.
```

---

## Future Improvements

- Support for multiple Panasonic products
- Model number detection
- Manual page citations
- Image-based troubleshooting
- Interactive troubleshooting workflows
- Service manual integration
