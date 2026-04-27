# llm.py

import openai

openai.api_key = "YOUR_API_KEY"


def generate_answer(query, context):
    """Generate answer using retrieved context"""

    prompt = f"""
    You are an AI assistant.

    Answer ONLY using the context below.
    If answer is not present, say "I don't know".

    Context:
    {context}

    Question:
    {query}
    """

    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response["choices"][0]["message"]["content"]