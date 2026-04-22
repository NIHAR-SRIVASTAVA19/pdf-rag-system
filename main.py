from dotenv import load_dotenv
from google import genai
from google.genai.types import GenerateContentConfig, ThinkingConfig

from tools import pdf_reader, retrieve_chunks

load_dotenv()
print("#" * 100)
print(" " * 40 + "PDF READING ASSISTANT")
print("#" * 100)


client = genai.Client()

chat = client.chats.create(
    model="gemini-2.5-flash",
    config=GenerateContentConfig(
        system_instruction="""
        You are pyPDF, a PDF assistant.

        RULES:
        1. ALWAYS call retrieve_chunks before answering any question.
        2. Use ONLY retrieved information.
        3. If retrieve_chunks returns nothing, say:
           "Information not found in document."
        4. Never answer from your own knowledge if its not greetings.
        5. You can modify the search queries which can give more relevant information
        """,
        tools=[pdf_reader, retrieve_chunks],
        thinking_config=ThinkingConfig(
            include_thoughts=True,
            thinking_budget=-1
        )
    )
)


def call_assistant(content: str):
    chat_response = chat.send_message(content)
    return chat_response.text


while True:
    user_input = input("USER-->>")
    if user_input.lower() in ["exit", "quit"]:
        break
    response = call_assistant(user_input)
    print(response)