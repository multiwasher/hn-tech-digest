"""HackerNews tech news digest with podcast-style audio summaries, sent via Gmail."""

from datetime import timedelta
from typing import Any

import mistralai.workflows as workflows
from pydantic import BaseModel, Field
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    mistralai_chat_complete,
    get_mistral_client,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ConnectorClient,
    connector,
    uses_connectors,
)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class HNItem(BaseModel):
    title: str
    url: str
    points: int = 0
    is_tech: bool = False
    summary: str = ""
    audio_base64: str = ""
    audio_filename: str = ""


class HNDigestInput(BaseModel):
    recipient_email: str = Field(description="Email address to send the digest to")
    max_items: int = Field(default=5, description="Maximum number of tech stories to include")
    voice_id: str = Field(default="gb_jane_neutral", description="TTS voice ID")


class HNDigestOutput(BaseModel):
    items_found: int
    tech_items: int
    emails_sent: int


# ---------------------------------------------------------------------------
# Connector declaration
# ---------------------------------------------------------------------------

gmail = connector("gmail")


# ---------------------------------------------------------------------------
# Activities
# ---------------------------------------------------------------------------


@workflows.activity(
    name="hn-fetch-frontpage",
    start_to_close_timeout=timedelta(seconds=30),
    retry_policy_max_attempts=3,
)
async def fetch_hn_frontpage() -> list[dict[str, Any]]:
    """Fetch the HackerNews front page and parse story titles and URLs."""
    import httpx
    import re

    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        response = await client.get("https://news.ycombinator.com/")
        response.raise_for_status()
        html = response.text

    items = []
    # Simple pattern that matches HN's current HTML structure
    story_pattern = re.compile(
        r'class="titleline".*?<a href="([^"]+)"[^>]*>([^<]+)</a>',
        re.DOTALL,
    )
    for match in story_pattern.finditer(html):
        url = match.group(1)
        title = match.group(2).strip()
        if "item?id=" in url:
            continue
        items.append({"title": title, "url": url})

    return items[:30]


@workflows.activity(
    name="hn-filter-tech",
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy_max_attempts=2,
)
async def filter_tech_stories(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Use LLM to classify which stories are technology-related."""
    import json
    import re

    if not items:
        return []

    titles_text = "\n".join(
        f"{i+1}. {item['title']} ({item['url']})" for i, item in enumerate(items)
    )

    request = ChatCompletionRequest(
        model="mistral-small-latest",
        messages=[
            UserMessage(
                content=f"""You are a tech news curator. From the following HackerNews stories, identify ONLY the ones that are genuinely about technology (programming, AI, software, hardware, startups, dev tools, science/tech policy). 

EXCLUDE: personal blogs, Ask HN, Show HN (unless clearly tech), job postings, book reviews, politics, and non-tech topics.

Stories:
{titles_text}

Respond with ONLY a JSON array of the 1-based indices of tech stories, like [1, 3, 5]. Do not include any other text."""
            )
        ],
    )
    result = await mistralai_chat_complete(request)
    content = result.choices[0].message.content
    if isinstance(content, list):
        content = "".join(c.text for c in content if hasattr(c, "text"))
    content = content.strip()

    match = re.search(r"\[([\d,\s]+)\]", content)
    if match:
        indices = json.loads(f"[{match.group(1)}]")
        return [items[i - 1] for i in indices if 1 <= i <= len(items)]
    return []


@workflows.activity(
    name="hn-summarize-story",
    start_to_close_timeout=timedelta(seconds=60),
    retry_policy_max_attempts=2,
)
async def summarize_story(story: dict[str, Any]) -> str:
    """Generate a brief podcast-style summary of a tech story."""
    request = ChatCompletionRequest(
        model="mistral-small-latest",
        messages=[
            UserMessage(
                content=f"""Write a brief, engaging podcast-style summary (2-3 sentences, about 50-80 words) for this tech news story. Make it sound like a tech podcast host introducing the headline.

Title: {story['title']}
URL: {story['url']}

Summary:"""
            )
        ],
    )
    result = await mistralai_chat_complete(request)
    content = result.choices[0].message.content
    if isinstance(content, list):
        content = "".join(c.text for c in content if hasattr(c, "text"))
    return content.strip()


@workflows.activity(
    name="hn-generate-audio",
    start_to_close_timeout=timedelta(seconds=120),
    retry_policy_max_attempts=2,
)
async def generate_audio(summary: str, voice_id: str) -> tuple[str, str]:
    """Generate podcast-style audio from summary text using Mistral TTS."""
    client = get_mistral_client()
    response = await client.audio.speech.complete(
        model="voxtral-mini-tts-3-0",
        input=summary,
        voice_id=voice_id,
        response_format="mp3",
    )
    audio_base64 = response.audio_data
    filename = f"summary_{hash(summary) % 10000}.mp3"
    return audio_base64, filename


@workflows.activity(
    name="hn-send-gmail-digest",
    start_to_close_timeout=timedelta(seconds=30),
    retry_policy_max_attempts=1,
)
async def send_gmail_digest(
    recipient: str,
    items: list[dict[str, Any]],
    client: ConnectorClient = Depends(gmail),
) -> dict[str, Any]:
    """Send the digest email with audio attachments via Gmail."""
    html_parts = [
        "<html><body>",
        "<h1>HackerNews Tech Digest</h1>",
        f"<p>{len(items)} tech stories found.</p>",
        "<hr>",
    ]
    attachments = []
    for i, item in enumerate(items, 1):
        html_parts.append(f"<h2>{i}. {item['title']}</h2>")
        html_parts.append(f'<p><a href="{item["url"]}">{item["url"]}</a></p>')
        html_parts.append(f"<p>{item['summary']}</p>")
        if item.get("audio_base64"):
            fname = item["audio_filename"]
            html_parts.append(f"<p>🎧 Audio: {fname}</p>")
            attachments.append(
                {
                    "content": item["audio_base64"],
                    "filename": fname,
                    "mimeType": "audio/mpeg",
                }
            )
        html_parts.append("<hr>")
    html_parts.append("</body></html>")
    html_body = "".join(html_parts)

    text_parts = ["HackerNews Tech Digest\n", f"{len(items)} tech stories.\n"]
    for i, item in enumerate(items, 1):
        text_parts.append(f"\n{i}. {item['title']}")
        text_parts.append(f"   {item['url']}")
        text_parts.append(f"   {item['summary']}")
        if item.get("audio_filename"):
            text_parts.append(f"   [Audio: {item['audio_filename']}]")
    text_body = "\n".join(text_parts)

    result = await client.call_tool(
        tool_name="send_email",
        arguments={
            "to": [recipient],
            "subject": f"HN Tech Digest — {len(items)} stories",
            "body": text_body,
            "htmlBody": html_body,
            "attachments": attachments,
        },
    )
    return result


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


@workflows.workflow.define(name="hn-tech-digest", on_behalf_of=True)
@uses_connectors(gmail)
class HNTechDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: HNDigestInput) -> HNDigestOutput:
        raw_items = await fetch_hn_frontpage()

        tech_items = await filter_tech_stories(raw_items)
        tech_items = tech_items[: input.max_items]

        processed = []
        for item in tech_items:
            summary = await summarize_story(item)
            audio_b64, audio_fname = await generate_audio(summary, input.voice_id)
            processed.append(
                {
                    "title": item["title"],
                    "url": item["url"],
                    "summary": summary,
                    "audio_base64": audio_b64,
                    "audio_filename": audio_fname,
                }
            )

        await send_gmail_digest(input.recipient_email, processed)

        return HNDigestOutput(
            items_found=len(raw_items),
            tech_items=len(processed),
            emails_sent=1,
        )
