
import os
import streamlit as st
import requests

# Backend URL: override with the BACKEND_URL environment variable (e.g. a Codespaces forwarded URL)
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860").rstrip("/")

st.set_page_config(page_title="AuroraStay Policy Assistant", page_icon="🏨", layout="wide")

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("⚙️ Parameters")
    k = st.slider("k (chunks to retrieve)", 1, 10, 3,
                  help="Number of relevant chunks fetched from the vector store.")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, step=0.1,
                            help="Lower values give more consistent, focused answers.")
    max_tokens = st.slider("Max tokens", 64, 2048, 512, step=64,
                           help="Maximum number of tokens in the generated answer.")

# ---------------- Main ----------------
st.title("AuroraStay Policy Assistant")
st.write("Ask a question about AuroraStay booking, room, refund or guest-conduct policies. "
         "Answers are based only on the hotel's policy documents.")

response_type = st.radio("Response mode", ["Answer only", "Answer + Relevant Chunks"], horizontal=True)

query = st.text_input(
    "Your question",
    placeholder="e.g., What is the pet fee at ASH-MIA Brickell?"
)

if st.button("Submit", type="primary"):

    if not query.strip():
        st.warning("Please enter a question.")
    else:
        endpoint = "/v1/answer" if response_type == "Answer only" else "/v1/answer_with_relevant_chunks"
        payload = {"query": query, "k": k, "temperature": temperature, "max_tokens": max_tokens}

        try:
            with st.spinner("Thinking…"):
                response = requests.post(f"{BACKEND_URL}{endpoint}", json=payload, timeout=120)

            if response.status_code == 200:
                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                if response_type != "Answer only":
                    st.subheader("Supporting sources")
                    for i, chunk in enumerate(result["relevant_chunks"], start=1):
                        with st.expander(f"Source chunk {i}"):
                            st.text(chunk)
            else:
                st.error(f"Unable to get a response from the RAG API. Status code: {response.status_code}")

        except requests.exceptions.RequestException:
            st.error("Unable to connect to the RAG API. Please make sure the backend service is running.")
