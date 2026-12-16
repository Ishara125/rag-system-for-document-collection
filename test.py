import os
from openai import OpenAI

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

response = client.chat.completions.create(
    model="openai/gpt-oss-120b",  # Updated model ID
    messages=[{"role": "user", "content": "Say 'Groq is working' in one sentence."}],
)
print(response.choices[0].message.content)