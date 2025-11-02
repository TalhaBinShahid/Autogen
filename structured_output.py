import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.messages import TextMessage
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

class CountryInfo(BaseModel):
    name: str
    capital: str
    population: int
    positive_aspects: list[str]

if api_key is None:
    raise ValueError("Google_API_KEY environment variable not set")

model_client = OpenAIChatCompletionClient(
    model="gemini-2.5-flash",
    api_key=api_key,
    response_format=CountryInfo
)

# Unstructured
unstructured_model_client = OpenAIChatCompletionClient(
    model="gemini-2.5-flash",
    api_key=api_key
)

agent = AssistantAgent(
    name="StructuredOutputAgent",
    model_client=model_client,
    system_message="You are a helpful assistant that provides structured information about countries.",
    description="An AI agent that provides structured output about countries."
)

unstructured_agent = AssistantAgent(
    name="UnstructuredOutputAgent",
    model_client=unstructured_model_client,
    system_message="You are a helpful assistant that provides information about countries.",
)

async def test_structured_output():
    text_msg = TextMessage(
        source="user",
        content="Provide information about Pakistan."
    )
    result = await agent.run(task=text_msg)
    structured_response = result.messages[-1].content
    print(structured_response)
    # try:
    #     structured_response = CountryInfo.model_validate_json(structured_response)
    # except ValidationError as e:
    #     print("Validation error:", e)
    #     return


async def test_unstructured_output():
    text_msg = TextMessage(
        source="user",
        content="Provide information about Pakistan."
    )
    result = await unstructured_agent.run(task=text_msg)
    unstructured_response = result.messages[-1].content
    print(unstructured_response)

if __name__ == "__main__":
    asyncio.run(test_unstructured_output())
    asyncio.run(test_structured_output())
    