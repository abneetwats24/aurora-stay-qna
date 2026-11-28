
import os
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

def log_retry(retry_state):
    err = retry_state.outcome.exception()
    wait_sec = retry_state.next_action.sleep
    print(f"[Attempt {retry_state.attempt_number}] Hit {err}. Retrying in {wait_sec:.1f} seconds...")

def retrieve(query: str, k: int = 2, vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

@retry(
    reraise=True,
    stop=stop_after_attempt(10),
    wait=wait_exponential(multiplier=2, min=4, max=30),
    before_sleep=log_retry,
)
def generate(query, retrieved_chunks, client, model_name) -> str:
    prompt = f"""
    You are an AI assistant helping AuroraStay Hotels staff answer guest questions using the hotel's policy documents.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely, including property-specific details when a property is named.
    4. Do not omit important conditions, exceptions, deadlines, fees, or approval requirements (e.g. "subject to availability", "unless the confirmation states otherwise").
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent fees, times, limits, deadlines, or policy details.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=dict(temperature=0.0, max_output_tokens=4086, thinking_config=types.ThinkingConfig(
            thinking_level="minimal"
        ))
    )

    if response is None or response.text is None:
        raise RuntimeError("The model returned no text")

    return response.text

def rag(
    query: str,
    k: int = 2,
    model_name: str = "gemini-3.1-flash-lite",
    vectorstore=None
):
    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)
    answer = generate(query=query, retrieved_chunks=retrieved_chunks, client=client, model_name=model_name)
    return answer, retrieved_chunks
