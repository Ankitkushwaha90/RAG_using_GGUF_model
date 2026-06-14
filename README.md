# 📚 RAG Document Q&A Agent with GGUF & ChatGPT

A Retrieval-Augmented Generation (RAG) application built with **Streamlit**, **LangChain**, **ChromaDB**, and **Hugging Face Embeddings** that allows users to upload PDF documents and ask natural language questions about their content.

The application supports both **local GGUF models** (via `llama.cpp`) and **OpenAI ChatGPT models**, enabling flexible deployment for offline or cloud-based AI workflows.

---

# ✨ Features

* 📄 Upload and process PDF documents
* 🔍 Automatic text extraction and chunking
* 🧠 Semantic search using vector embeddings
* 📚 ChromaDB vector database for retrieval
* 🤖 Support for local GGUF models using `llama.cpp`
* ☁️ Optional OpenAI ChatGPT integration
* 💬 Conversational document question answering
* 🛠️ LangChain tool-calling agent architecture
* 📝 Conversation memory for multi-turn interactions
* 📖 Display retrieved source passages for transparency
* 🎨 Interactive Streamlit web interface

---

# 🏗️ Architecture

```
                +----------------------+
                |   Upload PDF File    |
                +----------+-----------+
                           |
                           v
                +----------------------+
                |  PyPDFLoader          |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | Text Splitter         |
                | RecursiveCharacter... |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | HuggingFace           |
                | Embeddings            |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | Chroma Vector Store   |
                +----------+-----------+
                           |
                           v
                +----------------------+
                | Retriever Tool        |
                +----------+-----------+
                           |
                           v
          +--------------------------------------+
          | LangChain Tool Calling Agent         |
          |                                      |
          | • Local GGUF (LlamaCpp)              |
          | • ChatGPT (OpenAI API)               |
          +----------------+---------------------+
                           |
                           v
                +----------------------+
                | Streamlit Chat UI     |
                +----------------------+
```

---

# 🚀 How It Works

1. Upload a PDF document.
2. Extract text using `PyPDFLoader`.
3. Split the content into manageable chunks.
4. Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
5. Store vectors in ChromaDB.
6. Create a retriever for semantic search.
7. Use an AI agent to retrieve relevant passages and answer user questions.
8. Maintain conversation history for contextual follow-up questions.

---

# 🛠️ Technology Stack

* Python
* Streamlit
* LangChain
* ChromaDB
* Hugging Face Embeddings
* sentence-transformers
* llama.cpp
* GGUF models
* OpenAI Chat Models
* PyPDFLoader
* PyTorch

---

# 📂 Project Structure

```
project/
│
├── app.py
├── chroma_db/
├── models/
│   └── deepseek-llm-7b-chat-Q6_K.gguf
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

```bash
git clone <repository-url>

cd project

pip install -r requirements
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

Then open the local Streamlit URL in your browser.

---

# 🤖 Supported Models

## Local GGUF

Example:

* DeepSeek GGUF
* Llama GGUF
* Mistral GGUF
* Qwen GGUF

Configure the model path:

```text
./deepseek-llm-7b-chat-Q6_K.gguf
```

GPU acceleration is used automatically when CUDA is available.

---

## OpenAI ChatGPT

Switch to the ChatGPT option and configure your API key:

```bash
export OPENAI_API_KEY="your_api_key"
```

Supported models include:

* gpt-4o-mini
* gpt-4.1
* gpt-3.5-turbo (if available)

---

# 📖 Usage

1. Launch the application.
2. Upload a PDF.
3. Click **Process Document**.
4. Choose either:

   * Local GGUF model
   * ChatGPT (OpenAI)
5. Ask questions such as:

   * Summarize this document.
   * What are the key findings?
   * Explain the main concepts.
   * List important dates or entities.
   * What does the document say about a specific topic?

The assistant retrieves relevant passages before generating a response.

---

# 💡 Example Use Cases

* Research paper analysis
* Company policy search
* Legal document review
* Technical documentation assistant
* Academic study companion
* Knowledge base chatbot
* Internal enterprise document search

---

# 🔒 Privacy

When using a local GGUF model, document processing and inference can remain entirely on your own machine. When using OpenAI models, prompts and retrieved context are sent to the selected OpenAI API.

---

# 📈 Future Improvements

* Multi-PDF support
* Hybrid search (keyword + semantic)
* OCR for scanned PDFs
* Metadata filtering
* Citation-aware responses
* Streaming token generation
* Persistent chat sessions
* Multi-user authentication
* API endpoint with FastAPI
* Docker deployment
* Support for additional local LLM backends

---

# 📄 License

This project is intended for educational, research, and development purposes. Review the licenses of all third-party models and libraries before production deployment.
