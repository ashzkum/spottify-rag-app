import os
import streamlit as st
import requests

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)

# Page configuration
st.set_page_config(
    page_title="Spotify Architecture Assistant",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Minimal custom CSS
st.markdown("""
<style>

/* Main content width */
.block-container {
    max-width: 1000px;
    padding-top: 2.5rem;
    padding-bottom: 2rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #181818;
    border-right: 1px solid #303030;
}

/* Main heading */
h1 {
    font-size: 2rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.8px;
}

/* Sidebar headings */
[data-testid="stSidebar"] h3 {
    font-size: 0.95rem !important;
    color: #1DB954 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 0.8rem;
}

/* Chat input */
[data-testid="stChatInput"] {
    border-radius: 16px;
}

/* Buttons */
.stButton > button {
    border-radius: 8px;
    font-weight: 500;
    min-height: 42px;
}

/* Expanders */
[data-testid="stExpander"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #303030 !important;
}

</style>
""", unsafe_allow_html=True)


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------------------------
# Sidebar
# ---------------------------------

with st.sidebar:

    st.markdown("## 🎵 Spotify RAG")

    st.caption("Technical Knowledge Assistant")

    st.divider()

    st.markdown("### KNOWLEDGE BASE")

    with st.container(border=True):

        st.markdown("**📄 Spotify Architecture**")

        st.caption("PDF Document · 6 Pages")

    st.markdown("### TECHNOLOGY STACK")

    st.markdown("""
    - Frontend: Streamlit
    - Backend: FastAPI
    - RAG: LangChain
    - Vector DB: FAISS
    - LLM: GPT-4o mini
    """)

    st.divider()

    st.markdown("### BACKEND STATUS")

    try:

        response = requests.get(
            f"{API_URL}/health",
            timeout=3
        )

        if response.status_code == 200:
            st.success("Backend connected")
        else:
            st.error("Backend unavailable")

    except requests.RequestException:
        st.error("Backend offline")

    st.divider()

    if st.button(
        "＋ New conversation",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    st.caption("Powered by LangChain & OpenAI")


# ---------------------------------
# Main header
# ---------------------------------

st.title("Architecture Assistant")

st.caption(
    "Explore the Spotify web application architecture "
    "using AI-powered document search."
)

st.divider()


# ---------------------------------
# Welcome screen
# ---------------------------------

selected_question = None

if not st.session_state.messages:

    st.markdown("### How can I help you?")

    st.write(
        "Ask questions about the technology stack, "
        "microservices, databases or system architecture."
    )

    st.caption("SUGGESTED QUESTIONS")

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "💻 Frontend technology stack",
            use_container_width=True
        ):
            selected_question = (
                "What is the frontend technology stack?"
            )

        if st.button(
            "🗄️ Databases and storage",
            use_container_width=True
        ):
            selected_question = (
                "What databases and storage systems are used?"
            )

    with col2:

        if st.button(
            "⚙️ Backend architecture",
            use_container_width=True
        ):
            selected_question = (
                "Explain the backend architecture."
            )

        if st.button(
            "🎧 Music streaming",
            use_container_width=True
        ):
            selected_question = (
                "How does the music streaming service work?"
            )


# ---------------------------------
# Display PDF sources
# ---------------------------------

def display_sources(sources):

    if sources:

        with st.expander("📖 View PDF references"):

            for source in sources:

                st.markdown(
                    f"**Page {source['page']}**"
                )

                st.caption(source["content"])

                st.divider()


# ---------------------------------
# Display chat history
# ---------------------------------

for message in st.session_state.messages:

    avatar = (
        "🎵" if message["role"] == "assistant"
        else "👤"
    )

    with st.chat_message(
        message["role"],
        avatar=avatar
    ):

        st.markdown(message["content"])

        display_sources(
            message.get("sources", [])
        )


# ---------------------------------
# Chat input
# ---------------------------------

user_input = st.chat_input(
    "Ask about Spotify architecture..."
)

question = user_input or selected_question


# ---------------------------------
# Process question
# ---------------------------------

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user", avatar="👤"):

        st.markdown(question)

    with st.chat_message("assistant", avatar="🎵"):

        with st.spinner("Searching your knowledge base..."):

            try:

                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question},
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]

                sources = result.get("sources", [])

                st.markdown(answer)

                display_sources(sources)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

                st.rerun()

            except requests.RequestException:

                st.error(
                    "Unable to get a response. "
                    "Please check whether FastAPI is running."
                )
