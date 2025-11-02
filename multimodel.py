import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from autogen_agentchat.messages import TextMessage, MultiModalMessage
from autogen_core import Image as AGImage

from PIL import Image
from io import BytesIO
import requests
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
if api_key is None:
    raise ValueError("GOOGLE_API_KEY environment variable not set")
model_client = OpenAIChatCompletionClient(
    model="gemini-2.5-flash",
    api_key=api_key
)
agent = AssistantAgent(
    name="MultiModalAgent",
    model_client=model_client,
    system_message="You are a helpful assistant. Answer question accurately",
    description="An AI agent that can process and understand both text and images."
)

async def test_text_messages():
    text_msg = TextMessage(
    source="user",  # or "system", "assistant" depending on context
    content="What is the capital of Japan?"
    )
    result = await agent.run(task=text_msg)
    print(result.messages[-1].content)

async def test_image_messages():
    image_url = "https://picsum.photos/id/23/200/300"
    response = requests.get(image_url)
    pil_image = Image.open(BytesIO(response.content))

    ag_image = AGImage(pil_image)

    multimodal_msg = MultiModalMessage(
        source="user",
        content=["What is in the image?", ag_image]
    )

    result = await agent.run(task=multimodal_msg)
    print(result.messages[-1].content)

if __name__ == "__main__":
    asyncio.run(test_image_messages())
