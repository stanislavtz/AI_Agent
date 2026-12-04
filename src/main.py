from dotenv import load_dotenv
import os, uuid
from datetime import datetime

import gradio as gr

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def get_date():
    """Get the current date"""
    today = datetime.now().strftime('%Y-%m-%d')
    return today


def calculate(numbers: list[float | int]) -> float | int:
    """ Calculate the total sum of values """
    return sum(numbers)


def chat(message, history, thread_id):
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke(
        input={"messages": [{"role": "user", "content": message}]},
        config=config
    )

    last_response = response["messages"][-1].content[0]["text"]
    return last_response


conn = sqlite3.connect("ai_chat.db", check_same_thread=False)
checkpointer = SqliteSaver(conn)

llm = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

prompt = """
You are a helpful assistant.
Answer all user's prompts.
Use the get_date tool only if user is asking about the today's or current date.
Use calculate tool only if user is asking for sum of some numbers.
"""

agent = create_agent(
    model=llm,
    tools=[get_date, calculate],
    system_prompt=prompt,
    checkpointer=checkpointer)

with gr.Blocks() as block:
    gr.Markdown("# AI Chatbot")
    thread_id = gr.State(value=lambda: str(uuid.uuid4()))
    gr.ChatInterface(fn=chat, additional_inputs=[thread_id])

block.launch()