import os
from openai import OpenAI


client= OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
chat_completion= client.chat.completions.create(
    messages=[
        {"role":"user", "content": "Tell me funny jokes on Donald Trump US President"}
    ],
    model="gpt-5-mini",
)

print(chat_completion.choices[0].message.content)