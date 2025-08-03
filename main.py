
import os
from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent


async def run_agent():
    client = MultiServerMCPClient(
        {
         "Bright Data": {
            "command": "npx",
            "args": ["@brightdata/mcp"],
            "env": {
                "API_TOKEN": os.getenv("BRIGHT_DATA_API_TOKEN"),
            },
            "transport": "stdio",
            },
        }
    )
    tools = await client.get_tools()
    model= init_chat_model(
    model_provider="google_genai", 
    model="gemini-2.5-flash-lite", 
    api_key=os.getenv("GEMINI_API_KEY")
    )
    agent = create_react_agent(model,[tools[0]],prompt = "You are a web search agent, always use the Bright Data tool search_engine to fetch real-time web data.")
    agent_response = await agent.ainvoke({"messages": "who won ipl 2025?"})
    print(agent_response["messages"][-1].content)



if __name__ == "__main__":
    asyncio.run(run_agent())