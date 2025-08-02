import os
import json
import asyncio
from typing import List
from pydantic import BaseModel
from dotenv import load_dotenv
from serpapi import GoogleSearch
from openai import AsyncOpenAI
from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
)
import logfire

# Setup logging and instrumentation
logfire.configure()
logfire.instrument_openai_agents()

# Load environment variables
load_dotenv()

BASE_URL = os.getenv("BASE_URL")
API_KEY = os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")
GOOGLE_KEY = os.getenv("GOOGLE_KEY")

# Validate environment
missing = [name for name, value in {
    "BASE_URL": BASE_URL,
    "API_KEY": API_KEY,
    "MODEL_NAME": MODEL_NAME,
    "GOOGLE_KEY": GOOGLE_KEY
}.items() if not value]

if missing:
    raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

# OpenAI client
client = AsyncOpenAI(base_url=BASE_URL, api_key=API_KEY)

# --- Models ---
class News(BaseModel):
    position: int
    title: str
    link: str
    thumbnail: str
    publish_date: str

class FeckCheck(BaseModel):
    claim: str
    fact_check: str
    message: str
    sources: List[str]
    link: str

class Summery(BaseModel):
    title: str
    summery: str

# --- Tools ---
@function_tool
def search_news(topic: str) -> list[dict]:
    """Search news based on user topic."""
    params = {
        "engine": "google_news",
        "q": topic,
        "api_key": GOOGLE_KEY,
    }
    results = GoogleSearch(params).get_dict()
    news_items = results.get("news_results", [])[:10]

    return [
        News(
            position=item["position"],
            title=item["title"],
            link=item["link"],
            thumbnail=item.get("thumbnail", ""),
            publish_date=item.get("date", "")
        ).model_dump() for item in news_items
    ]

@function_tool
def search(topic: str) -> List[dict]:
    """Search general content based on user topic."""
    params = {
        "engine": "google",
        "q": topic,
        "hl": "en",
        "api_key": GOOGLE_KEY,
    }
    results = GoogleSearch(params).get_dict()
    return [
        {
            "title": item["title"],
            "link": item["link"],
            "snippet": item.get("snippet", ""),
        } .model_dump() for item in results.get("organic_results", [])[:10]
    ]

# --- Agents ---
get_trending_news = Agent(
    name="Trending News",
    instructions="""
You are a trending news agent. Retrieve the top 10 most recent news articles for a given topic
Do not speculate or offer opinions. Use the `search_news` tool only.
""",
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[search_news],
    output_type=List[News]
)

fact_check_claim = Agent(
    name="Fact Checker",
    handoff_description="Verifies factual claims using real-time web search.",
    instructions="""
You are a fact-checking agent. Search reliable sources to determine the validity of a claim.
Use only the `search` tool. Output must include sources and a verdict: True, False, or Inconclusive.
""",
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[search],
    output_type=FeckCheck
)

news_summarizer_agent = Agent(
    name="News Summarizer",
    handoff_description="Summarizes pasted articles or topics into 3-5 bullet points.",
    instructions="""
You are a summarizer. If given a pasted article, extract the top 3-5 facts. If given a topic, use `search` and summarize 1–2 articles.
Avoid opinions. Use abstractive summarization where possible.
""",
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    tools=[search],
    output_type=Summery
)

# Controller agent
news_sense_controller = Agent(
    name="NewsSense Controller",
    handoff_description="Routes user queries to the appropriate news agent.",
    instructions="""
You are a controller. Classify intent as either:
- "Trending" → Delegate to `get_trending_news`
- "Fact Check" → Delegate to `fact_check_claim`
- "Summarize" → Delegate to `news_summarizer_agent`

Never answer directly. Always delegate based on detected intent.
""",
    model=OpenAIChatCompletionsModel(model=MODEL_NAME, openai_client=client),
    handoffs=[get_trending_news, fact_check_claim, news_summarizer_agent],
)

# --- Main loop ---
async def main():
    print("🔍 Welcome to NewsSense!")
    while True:
        user_input = input("\n🧠 Ask me anything (or type 'exit'): ")
        if user_input.lower() == "exit":
            break
        try:
            result = await Runner.run(news_sense_controller, user_input)
            print("\n✅ FINAL RESPONSE:")
            
            # Handle different output types
            if hasattr(result.final_output, 'model_dump'):
                # Pydantic model
                output = result.final_output.model_dump()
            elif isinstance(result.final_output, list) and result.final_output and hasattr(result.final_output[0], 'model_dump'):
                # List of Pydantic models
                output = [item.model_dump() for item in result.final_output]
            else:
                # Already serializable
                output = result.final_output
                
            print(json.dumps(output, indent=2, ensure_ascii=False))
        except Exception as e:
            print("❌ Error:", str(e))

if __name__ == "__main__":
    asyncio.run(main())
