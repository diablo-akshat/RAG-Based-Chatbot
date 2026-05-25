import streamlit as st
import os
import traceback
from collections import defaultdict
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from dotenv import load_dotenv

def get_context_retriever_chain(vectordb):
    """
    Create a context retriever chain for generating responses based on the chat history and vector database

    Parameters:
    - vectordb: Vector database used for context retrieval

    Returns:
    - retrieval_chain: Context retriever chain for generating responses
    """
    # Load environment variables (gets api keys for the models)
    load_dotenv(override=True)

    # --- LOGGING: Verify API key is loaded ---
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        print("[ERROR] GOOGLE_API_KEY is NOT set in environment!")
        raise ValueError("GOOGLE_API_KEY is missing. Check your .env file.")
    print(f"[LOG] GOOGLE_API_KEY loaded: {api_key[:8]}...{api_key[-4:]} (length={len(api_key)})")

    # Initialize the model, set the retreiver and prompt for the chatbot
    print("[LOG] Initializing ChatGoogleGenerativeAI model: gemini-2.0-flash")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2)
    retriever = vectordb.as_retriever()
    print(f"[LOG] Retriever created from vectordb: {type(vectordb).__name__}")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a chatbot. You'll receive a prompt that includes a chat history and retrieved content from the vectorDB based on the user's question. Your task is to respond to the user's question using the information from the vectordb, relying as little as possible on your own knowledge. If for some reason you don't know the answer for the question, or the question cannot be answered because there's no context, ask the user for more details. Do not invent an answer. Answer the questions from this context: {context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ])

    # Create chain for generating responses and a retrieval chain
    chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    retrieval_chain = create_retrieval_chain(retriever, chain)
    print("[LOG] Retrieval chain created successfully.")
    return retrieval_chain

def get_response(question, chat_history, vectordb):
    """
    Generate a response to the user's question based on the chat history and vector database

    Parameters:
    - question (str): The user's question
    - chat_history (list): List of previous chat messages
    - vectordb: Vector database used for context retrieval

    Returns:
    - response: The generated response
    - context: The context associated with the response
    """
    print(f"\n{'='*60}")
    print(f"[LOG] User question received: {question!r}")

    # --- STEP 1: Build chain ---
    print("[LOG] Step 1: Building retrieval chain...")
    chain = get_context_retriever_chain(vectordb)
    print("[LOG] Step 1 DONE: Retrieval chain ready.")

    # --- STEP 2: Vector retrieval + Gemini API call ---
    print("[LOG] Step 2: Invoking chain (vector retrieval + Gemini call)...")
    try:
        response = chain.invoke({"input": question, "chat_history": chat_history})
        print(f"[LOG] Step 2 DONE: Got response keys: {list(response.keys())}")
    except Exception as e:
        print(f"[ERROR] Step 2 FAILED during chain.invoke:")
        traceback.print_exc()
        raise

    # --- STEP 3: Extract answer and context ---
    print("[LOG] Step 3: Extracting answer and context...")
    answer = response.get("answer", "")
    context = response.get("context", [])
    print(f"[LOG] Step 3 DONE: Answer length={len(answer)}, Context docs={len(context)}")
    print(f"[LOG] Answer preview: {answer[:200]!r}")

    return answer, context

def chat(chat_history, vectordb):
    """
    Handle the chat functionality of the application

    Parameters:
    - chat_history (list): List of previous chat messages
    - vectordb: Vector database used for context retrieval

    Returns:
    - chat_history: Updated chat history
    """
    user_query = st.chat_input("Ask a question:")

    if user_query is not None and user_query != "":
        print(f"\n[LOG] ---- New chat query: {user_query!r} ----")

        # --- STEP 4: Generate response ---
        print("[LOG] Step 4: Calling get_response()...")
        try:
            with st.spinner("Thinking..."):
                response, context = get_response(user_query, chat_history, vectordb)
            print("[LOG] Step 4 DONE: get_response() returned successfully.")
        except Exception as e:
            err_msg = f"Error generating response: {e}\n\n{traceback.format_exc()}"
            print(f"[ERROR] Step 4 FAILED:\n{err_msg}")
            st.error(err_msg)
            return chat_history

        # --- STEP 5: Update chat history ---
        print("[LOG] Step 5: Updating chat history...")
        chat_history = chat_history + [HumanMessage(content=user_query), AIMessage(content=response)]
        print(f"[LOG] Step 5 DONE: chat_history now has {len(chat_history)} messages.")

        # --- STEP 6: Display source in sidebar ---
        print("[LOG] Step 6: Displaying source in sidebar...")
        with st.sidebar:
            metadata_dict = defaultdict(list)
            for metadata in [doc.metadata for doc in context]:
                metadata_dict[metadata['source']].append(metadata['page'])
            for source, pages in metadata_dict.items():
                st.write(f"Source: {source}")
                st.write(f"Pages: {', '.join(map(str, pages))}")
        print("[LOG] Step 6 DONE.")

    # --- STEP 7: Render chat history to UI ---
    print(f"[LOG] Step 7: Rendering {len(chat_history)} messages to UI...")
    for message in chat_history:
        with st.chat_message("AI" if isinstance(message, AIMessage) else "Human"):
            st.write(message.content)
    print("[LOG] Step 7 DONE: UI render complete.")

    return chat_history