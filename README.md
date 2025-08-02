# NewsSense 🔍

AI-powered news assistant with trending news, fact-checking, and summarization capabilities.

## Features

- **Trending News**: Get top 10 recent articles on any topic
- **Fact Checking**: Verify claims with reliable sources
- **News Summarization**: Extract key facts from articles or topics

## Setup

1. Install dependencies:
```bash
pip install openai serpapi python-dotenv pydantic agents logfire
```

2. Setup Logfire:
```bash
logfire auth
```

3. Create `.env` file:
```env
BASE_URL=your_openai_base_url
API_KEY=your_openai_api_key
MODEL_NAME=your_model_name
GOOGLE_KEY=your_serpapi_key
```

4. Run:
```bash
python main.py
```

## Usage

- **Trending**: "What's trending in politics?"
- **Fact Check**: "Is climate change real?"
- **Summarize**: "Summarize recent AI developments"

Type `exit` to quit.

## Monitoring

View logs at: https://logfire-us.pydantic.dev/abudaudhossain/starter-project