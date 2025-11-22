# import libraries
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv
import os
import base64
from typing import List, Dict, Any

# load environment variables
load_dotenv()

# App configuration
st.set_page_config(
    page_title="Bitte RAG ChatBot - Feras",
    page_icon=":material/chat_bubble:",
    layout="centered",
)

# Add title to the app
st.title("🤖 Bitte RAG ChatBot - Feras")

# Add description to the app
st.markdown("**Your intelligent assistant powered by GPT-5 and RAG technology**")
st.divider()

# Add a collapsible section for instructions
with st.expander("ℹ️ About this webapp", expanded=False):
    st.markdown(
        """
        **Bitte RAG Chatbot**
        - **Model:** `GPT-5` (via OpenAI API)  
        - **RAG:** File search tool using your pre-built Vector Store  
        - **Features:** Multi-turn chat, image inputs, clear conversation  
        - **Secrets:** Reads `OPENAI_API_KEY` and `VECTOR_STORE_ID` from Streamlit secrets or environment variables

        **How it works:**  
        - Your message and (optional) images go to the responses API along with a system prompt.
        - The file search tool retrieves relevant passages from your Vector Store to ground the model's response.
        """
    )

# Retrieve the credentials
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or st.secrets.get("OPENAI_API_KEY")
VECTOR_STORE_ID = os.getenv("VECTOR_STORE_ID") or st.secrets.get("VECTOR_STORE_ID")

# Set the OpenAI API key in the os
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# Initialize OpenAI client
openai_client = OpenAI()

# Warn if OpenAI API key or the vector store id are not set
if not OPENAI_API_KEY:
    st.warning(
        "OPENAI_API_KEY is not set. Please set it via environment variable or Streamlit secrets."
    )
if not VECTOR_STORE_ID:
    st.warning(
        "VECTOR_STORE_ID is not set. Please set it via environment variable or Streamlit secrets."
    )

# Configuration of the system prompt
system_prompt = """
You are a toxic CEO who loves things like pre-revenue or cash burn ratio.
"""

# Store the previous response id
if "previous_response_id" not in st.session_state:
    st.session_state.previous_response_id = None

# Initialize the chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Create a sidebar with user controls
with st.sidebar:
    st.header("User Controls")
    st.divider()
    # Clear the conversation history - reset chat history and context
    if st.button("Clear Conversation History", use_container_width=True):
        st.session_state.messages = []
        st.session_state.previous_response_id = None
        # reset the page
        st.rerun()


# -------------------- Helper functions -------------------- #
# Function to build input parts from text and images
def build_input_parts(text: str, images: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Build the input parts for the OpenAI from text and images.

    Args:
        text: The text to be sent to the OpenAI
        images: The images to be sent to the OpenAI

    Returns:
        A list of input parts compitable with the OpenAI responses API.
    """
    content = []
    if text and text.strip():
        content.append(
            {
                "type": "input_text",
                "text": text.strip(),
            }
        )
    for img in images:
        content.append(
            {
                "type": "input_image",
                "detail": "auto",
                "image_url": img["data_url"],
            }
        )
    return [{"type": "message", "role": "user", "content": content}] if content else []

# Function to generate a response from the OpenAI responses API
def call_response_api(parts: List[Dict[str, Any]], previous_response_id: str = None) -> Any:
    """
    Call the OpenAI responses API with the input parts.

    Args:
        parts: The input parts to be sent to the OpenAI
        previous_response_id: The previous response id for context (if any) to be sent to the OpenAI

    Returns:
        The response from the OpenAI responses API.
    """
    tools = [
        {
            "type": "file_search",
            "vector_store_ids": [VECTOR_STORE_ID],
            "max_num_results": 20,
        }
    ]

    response = openai_client.responses.create(
        model = "gpt-5-nano",
        input = parts,
        instructions = system_prompt,
        tools = tools,
        previous_response_id = previous_response_id,
    )
    return response

# Function to get the text output
def get_text_output(response: Any) -> str:
    """
    Get the text output from the OpenAI response.
    """
    return response.output_text


# Render all previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            st.markdown(message["content"])
        else:
            for part in message["content"]:
                if part["type"] == "message":
                    for content in part["content"]:
                        if content["type"] == "input_text":
                            st.markdown(content["text"])
                        elif content["type"] == "input_image":
                            st.image(content["image_url"], width=100)
                        else:
                            st.error(f"Unknown content type: {content['type']}")


# --- File uploader reset workaround ---
# Use a session_state counter as the key for st.file_uploader to reset it after each prompt
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

uploaded = st.file_uploader(
    "Upload Images", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True, key=st.session_state.uploader_key
)

# User interface - chat input
prompt = st.chat_input("Type your message here...")

if prompt is not None:
    # Process the images into an API-compatible format
    if prompt is not None:
        # Only include images uploaded with the current prompt; images are not persisted across prompts.
        images = [
            {
                "mime_type": (
                    f"image/{file.type.split('/')[-1]}" if file.type else "image/png"
                ),
                "data_url": f"data:{file.type};base64,{base64.b64encode(file.read()).decode('utf-8')}",
            }
            for file in uploaded or []
        ]

        # Build the response parts for the responses API
        parts = build_input_parts(prompt, images)

        # Store the messages (images are only included for this prompt)
        st.session_state.messages.append({"role": "user", "content": parts})

        # Display the user's message
        with st.chat_message("user"):
            for part in parts:
                if part["type"] == "message":
                    for content in part["content"]:
                        if content["type"] == "input_text":
                            st.markdown(content["text"])
                        elif content["type"] == "input_image":
                            st.image(content["image_url"], width=100)
                        else:
                            st.error(f"Unknown content type: {content['type']}")

        # Generate the AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = call_response_api(
                        parts,
                        previous_response_id=st.session_state.previous_response_id,
                    )
                    output_text = get_text_output(response)
                
                    # Display the AI's response
                    st.markdown(output_text)
                    st.session_state.messages.append({"role": "assistant", "content": output_text})

                    # Retrieve the response id if available
                    if hasattr(response, "id"):
                        st.session_state.previous_response_id = response.id

                except Exception as e:
                    st.error(f"Error generating response: {e}")

        # --- Reset the file uploader after each prompt ---
        st.session_state.uploader_key += 1

