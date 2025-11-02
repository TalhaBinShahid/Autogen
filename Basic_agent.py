
from urllib import response
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

model_client = OpenAIChatCompletionClient(
    model="gemini-2.5-flash",
    model_info=ModelInfo(vision=True, function_calling=True, json_output=True, family="unknown", structured_output=True),
    api_key=api_key
)

assistant = AssistantAgent(name="Assistant", model_client=model_client, description="A helpful AI assistant.")


async def async_main():
    # response = await model_client.create([UserMessage(content="What is the capital of France?", source="user")])
    result = await assistant.run(task="What is the capital of Pakistan?Tell us some interesting facts about it as well.")
    print(result.messages[-1].content)
    


if __name__ == "__main__":
    import asyncio

    asyncio.run(async_main())