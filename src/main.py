from dotenv import load_dotenv
import os
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

import gradio as gr

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def get_date():
    """Get the current date"""
    today = datetime.now().strftime('%Y-%m-%d')
    return today


def calculate(numbers: list[float | int]) -> float | int:
    """ Calculate the total sum of values """
    return sum(numbers)


llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

prompt = """
You are a helpful assistant.
Answer all user's prompts.
Use the get_date tool only if user is asking about the today's or current date.
Use calculate tool only if user is asking for sum of some numbers.
"""

agent = create_agent(model=llm, tools=[get_date, calculate], system_prompt=prompt)


def chat(message, history):
    response = agent.invoke({"messages": [{"role": "user", "content": message}]})
    last_response = response["messages"][-1].content[0]["text"]
    return last_response


with gr.Blocks() as block:
    gr.Markdown("# AI Chatbot")
    gr.ChatInterface(fn=chat)

block.launch()