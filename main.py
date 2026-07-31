import json
import os

from dotenv import load_dotenv

load_dotenv()
from exa_py import Exa
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_exa import ExaFindSimilarResults, ExaSearchResults, ExaSearchRetriever
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
exa = Exa(api_key=os.environ["EXA_API_KEY"])
# Initialize Exa Tools
search_tool = ExaSearchResults(exa_api_key=os.environ["EXA_API_KEY"])

class Source(BaseModel):
    """A source of information."""
    url:str = Field(description="The URL of the source.")
    
class AgentResponse(BaseModel):
    """The response from the agent."""
    answer: str = Field(description="The answer to the question.")
    sources: list[Source] = Field(description="The sources of information used to generate the answer.")

@tool
def search_web(query: str) -> str:
    """Search for relevant documents in Exa based on the query."""
    result = search_tool._run(
        query=query,
        num_results=1,
        highlights=True,
        text_contents_options={"max_characters": 2000},
        summary={"query": "generate one liner"},
    )
    return str(result)


llm = ChatOllama(
    model="qwen3.5:4b", base_url=os.getenv("OLLAMA_URL")
)
tools = [search_web]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    result = agent.invoke(
        {
            "messages": HumanMessage(
                content="What is today’s weather in Beirut, Lebanon?"
            )
        }
    )
    return result


if __name__ == "__main__":
    main()
