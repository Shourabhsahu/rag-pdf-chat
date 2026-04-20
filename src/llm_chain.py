import google.generativeai as genai
from utils.config import GEMINI_API_KEY, LLM_MODEL, LLM_TEMPERATURE, MAX_TOKENS
from utils.cache import query_cache

genai.configure(api_key=GEMINI_API_KEY)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.
Rules:
- Only answer from the given context
- If the answer is not in the context, say "I couldn't find this in the document"
- Be concise and accurate
- Cite which part of the context supports your answer"""


def generate_answer(query: str, context_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(context_chunks)

    cached = query_cache.get(query, context)
    if cached:
        return cached

    model = genai.GenerativeModel(
        model_name=LLM_MODEL,
        system_instruction=SYSTEM_PROMPT,
        generation_config=genai.GenerationConfig(
            temperature=LLM_TEMPERATURE,
            max_output_tokens=MAX_TOKENS,
        ),
    )

    prompt = f"Context:\n{context}\n\nQuestion: {query}"
    response = model.generate_content(prompt)
    answer = response.text

    query_cache.set(query, context, answer)
    return answer
