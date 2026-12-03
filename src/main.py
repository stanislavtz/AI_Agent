from dotenv import load_dotenv
import os
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def get_date():
    """ Get the current date """
    today = datetime.today().strftime('%Y-%m-%d')
    return today


def calculate(numbers: list[float | int]) -> float | int:
    """ Calculate the total sum of values """
    return sum(numbers)


llm = ChatGoogleGenerativeAI(model="gemini-3-flash-preview")

prompt = """
You are a helpful assistant.
Use the get_date tool if user is asking about the today's date.
Use calculate tool if user is asking for calculation some numbers.
"""

agent = create_agent(model=llm, tools=[get_date, calculate], system_prompt=prompt)

user_query = input("Enter your query: ")

response = agent.invoke({"messages": [{"role": "user", "content": user_query}]})

print(response["messages"][-1].content[0]["text"])

