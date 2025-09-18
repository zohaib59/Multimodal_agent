import streamlit as st
from dotenv import load_dotenv
load_dotenv()

import time
from PIL import Image as PILImage
import io

from agno.agent import Agent
from agno.media import Image
from agno.models.openai import OpenAIChat
from agno.tools.duckduckgo import DuckDuckGoTools

# Initialize session state
if "agent_active" not in st.session_state:
    st.session_state.agent_active = False
if "agent" not in st.session_state:
    st.session_state.agent = None

# UI Header
st.title("🩺 Medical Intelligence Agent")
st.markdown("Upload a medical report or image and ask your question.")

# Sidebar controls
if st.sidebar.button("🔴 End Session"):
    st.session_state.agent_active = False
    st.session_state.agent = None
    st.success("Session ended. API usage stopped.")
    st.stop()

if st.sidebar.button("🟢 Start Agent"):
    st.session_state.agent_active = True
    st.session_state.agent = Agent(
        model=OpenAIChat(id="gpt-4o"),  # ✅ Multimodal model
        tools=[DuckDuckGoTools()],
        markdown=True,
    )

# Main interaction
if st.session_state.agent_active and st.session_state.agent:
    uploaded_image = st.file_uploader("Upload an image (rash, injury, etc.)", type=["jpg", "jpeg", "png"])
    uploaded_report = st.file_uploader("Upload a medical report (PDF)", type=["pdf"])
    user_query = st.text_area("Enter your medical query")

    if st.button("🧠 Analyze"):
        images = []
        documents = []

        # ✅ Compress and resize image before sending
        if uploaded_image:
            pil_image = PILImage.open(uploaded_image)
            pil_image = pil_image.resize((512, 512))  # Resize for faster processing
            buffer = io.BytesIO()
            pil_image.save(buffer, format="JPEG", quality=85)
            image_bytes = buffer.getvalue()
            images.append(Image(content=image_bytes))

        if uploaded_report:
            documents.append(uploaded_report)  # Assuming agent accepts file-like objects

        if user_query:
            st.info("Analyzing... Please wait.")
            start = time.time()

            # ✅ Get response and display it in Streamlit
            response = st.session_state.agent.run(
                user_query,
                images=images,
                documents=documents,
            )

            st.markdown(response.content)
  # ✅ Show response in UI
            st.caption(f"⏱️ Response time: {round(time.time() - start, 2)} seconds")

            # Emergency alert logic
            emergency_keywords = [
                "severe", "bleeding", "infection", "fever", "pus",
                "swelling", "difficulty breathing", "chest pain", "dizziness"
            ]
            if any(word in user_query.lower() for word in emergency_keywords):
                st.error("⚠️ This may be a medical emergency. Please consult a doctor or visit a clinic immediately.")
else:
    st.warning("Agent is inactive. Please start the session from the sidebar.")
