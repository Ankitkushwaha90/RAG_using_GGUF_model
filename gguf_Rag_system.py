import streamlit as st
import os
import tempfile
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.llms import LlamaCpp
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools.retriever import create_retriever_tool
from langchain.schema import Document
from langchain.memory import ConversationBufferMemory
import torch

# Page config
st.set_page_config(page_title='RAG Agent with GGUF & ChatGPT', page_icon='📚', layout='wide')
st.title('📚 RAG Document Q&A Agent with DeepSeek GGUF & ChatGPT')
st.markdown('Upload a PDF, view its content, load the GGUF model or use ChatGPT, and ask questions using an intelligent agent for document understanding!')

# Initialize session state
if 'processed' not in st.session_state:
    st.session_state.processed = False
    st.session_state.db = None
    st.session_state.model_path = None
    st.session_state.documents = []
    st.session_state.agent_executor = None
    st.session_state.memory = None

# Sidebar for uploads and settings
with st.sidebar:
    st.header('Document & Model Setup')
    uploaded_file = st.file_uploader('Choose a PDF file', type='pdf')
    model_option = st.radio('Choose Model', ['Local GGUF (DeepSeek-7B-Chat)', 'ChatGPT (OpenAI API)'])
    
    if model_option == 'Local GGUF (DeepSeek-7B-Chat)':
        model_path = st.text_input('GGUF Model Path', value='./deepseek-llm-7b-chat-Q6_K.gguf', help='Path to the GGUF model file')
    else:
        model_path = None
        st.info('Using ChatGPT via OpenAI API. Ensure OPENAI_API_KEY is set in environment.')
    
    chunk_size = st.slider('Chunk Size', 500, 2000, 1000)
    chunk_overlap = st.slider('Chunk Overlap', 0, 500, 200)
    
    if st.button('Process Document'):
        if uploaded_file is not None:
            with st.spinner('Processing document and loading model...'):
                try:
                    # Save uploaded file temporarily
                    temp_path = os.path.join(tempfile.gettempdir(), 'temp_doc.pdf')
                    with open(temp_path, 'wb') as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Load and store document
                    loader = PyPDFLoader(temp_path)
                    documents = loader.load()
                    st.session_state.documents = documents
                    
                    # Split into chunks
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap
                    )
                    texts = text_splitter.split_documents(documents)
                    
                    # Embeddings (CPU/GPU compatible)
                    embeddings = HuggingFaceEmbeddings(
                        model_name="sentence-transformers/all-MiniLM-L6-v2",
                        model_kwargs={"device": "cuda" if torch.cuda.is_available() else "cpu"}
                    )
                    
                    # Create vector store
                    db = Chroma.from_documents(texts, embeddings, persist_directory='./chroma_db')
                    db.persist()
                    
                    # Load LLM based on option
                    if model_option == 'Local GGUF (DeepSeek-7B-Chat)' and model_path:
                        llm = LlamaCpp(
                            model_path=model_path,
                            n_gpu_layers=-1 if torch.cuda.is_available() else 0,
                            n_batch=512,
                            n_ctx=2048,
                            n_threads=8,
                            temperature=0.7,
                            top_p=0.9,
                            verbose=False,
                            f16_kv=True,
                        )
                    else:
                        llm = ChatOpenAI(
                            model="gpt-4o-mini",  # Or "gpt-3.5-turbo" for cost-efficiency
                            temperature=0.7,
                            streaming=False
                        )
                    
                    # Create retriever tool
                    retriever = db.as_retriever(search_kwargs={"k": 3})
                    tool = create_retriever_tool(
                        retriever,
                        "document_search",
                        "Searches and returns relevant excerpts from the uploaded PDF document."
                    )
                    
                    # Agent setup with tool-calling compatible prompt
                    system_prompt = (
                        "You are an intelligent agent specialized in document understanding. "
                        "Use the document_search tool to find relevant information before answering. "
                        "Provide concise, accurate responses and cite sources when possible."
                    )
                    prompt = ChatPromptTemplate.from_messages([
                        ("system", system_prompt),
                        MessagesPlaceholder(variable_name="chat_history", optional=True),
                        ("human", "{input}"),
                        MessagesPlaceholder(variable_name="agent_scratchpad"),
                    ])
                    
                    # Use tool-calling agent for better compatibility
                    agent = create_tool_calling_agent(llm, [tool], prompt)
                    
                    # Memory for chat history
                    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
                    
                    agent_executor = AgentExecutor(
                        agent=agent,
                        tools=[tool],
                        verbose=True,
                        handle_parsing_errors=True,
                        memory=memory
                    )
                    
                    # Store in session state
                    st.session_state.db = db
                    st.session_state.model_path = model_path
                    st.session_state.model_option = model_option
                    st.session_state.agent_executor = agent_executor
                    st.session_state.memory = memory
                    st.session_state.processed = True
                    
                    # Clean up
                    os.remove(temp_path)
                    
                    st.success(f'Document processed, indexed, and {model_option} agent initialized!')
                except Exception as e:
                    st.error(f'Error: {e}')
        else:
            st.warning('Please upload a PDF.')

# Main interface with tabs
if st.session_state.processed:
    tab1, tab2 = st.tabs(['Document Content', 'Ask the Agent'])
    
    # Tab 1: Display document content
    with tab1:
        st.header('Document Content')
        if st.session_state.documents:
            full_content = "\n\n".join([doc.page_content for doc in st.session_state.documents])
            st.text_area('Full Extracted Text', full_content, height=400)
            st.info(f'Document has {len(st.session_state.documents)} pages and {len(full_content)} characters.')
        else:
            st.info('No document content available.')
    
    # Tab 2: Agent-based querying
    with tab2:
        st.header('Ask Questions about Related Data')
        if 'messages' not in st.session_state:
            st.session_state.messages = []
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message['role']):
                st.markdown(message['content'])
        
        # Chat input
        if prompt := st.chat_input('Ask about the document (e.g., "Summarize key points" or "What data is related to X?"):'):
            st.session_state.messages.append({'role': 'user', 'content': prompt})
            with st.chat_message('user'):
                st.markdown(prompt)
            
            with st.chat_message('assistant'):
                with st.spinner('Agent thinking...'):
                    try:
                        # Use agent with memory
                        result = st.session_state.agent_executor.invoke({"input": prompt})
                        response = result['output']
                        st.markdown(response)
                        st.session_state.messages.append({'role': 'assistant', 'content': response})
                        
                        # Display sources
                        with st.expander('Retrieved Sources'):
                            retriever = st.session_state.db.as_retriever(search_kwargs={"k": 3})
                            docs = retriever.get_relevant_documents(prompt)
                            for i, doc in enumerate(docs):
                                st.write(f"**Source {i+1}:**")
                                st.write(doc.page_content[:200] + '...')
                                if hasattr(doc, 'metadata') and doc.metadata:
                                    st.write(f"Metadata: {doc.metadata}")
                    except Exception as e:
                        st.error(f'Error generating response: {e}')
else:
    st.info('👈 Please upload and process a document in the sidebar to start.')