
import os
from openai import OpenAI

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError("GROQ_API_KEY is not configured.")

client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": (
                "Classify this incident: Database connection failures "
                "affect 80% of users. The server is reachable, but the "
                "connection pool is exhausted. Return severity, category, "
                "probable root cause, and escalation team."
            )
        }
    ],
    temperature=0
)

print(response.choices[0].message.content)
print("\nUsage:", response.usage)
