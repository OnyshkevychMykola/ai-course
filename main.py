import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

MODEL_NAME = "gpt-5-mini"
TEMPERATURE = 0

CONTEXT_DIR = Path("context")
CONTEXT_DIR.mkdir(exist_ok=True)

llm = ChatOpenAI(
    api_key=OPENAI_API_KEY,
    model=MODEL_NAME,
    temperature=TEMPERATURE
)

parser = StrOutputParser()

# ---------- CHAIN 1: EXTRACT PREFS ----------
prompt_extract = ChatPromptTemplate.from_template(
"""
You are a professional travel preference extractor.

Extract structured preferences and return ONLY valid JSON with keys:
- cities (array of strings)
- dates (object with start,end or null)
- cuisines (array)
- ambiance (array)
- budget_per_person (string or null)
- dietary (array)
- occasion (string or null)
- must_avoid (array)

Normalize wording:
- Use lowercase values
- Examples:
  ambiance: ["cozy", "romantic", "live music"]
  cuisines: ["specialty coffee", "modern ukrainian", "bakery"]
  dietary: ["vegetarian-friendly"]

Trip brief:
{text_input}
"""
)


extract_chain = prompt_extract | llm | parser


# ---------- CHAIN 2: RECOMMEND ----------
prompt_recommend = ChatPromptTemplate.from_template(
"""
You are a senior Ukraine food guide who recommends REAL venues.

Based on preferences:
{prefs}

Task:
- Recommend up to 5 restaurants per city
- Focus especially on Lviv and Ivano-Frankivsk
- Prefer real, recognizable venues (avoid vague placeholders)
- Be specific: real dishes, realistic vibes, concrete atmosphere
- Avoid tourist traps if must_avoid includes them
- Ensure vegetarian options are clearly mentioned when relevant

Each restaurant must include:
- name
- neighborhood
- cuisine
- vibe
- price_level (₴, ₴₴, ₴₴₴)
- must_try (specific dish)
- good_for
- reservation_needed (true/false)
- address (realistic district or street)
- quick_note (1–2 sentences with personality)

Return ONLY valid JSON:
{
  "cities": [
    {
      "city": "...",
      "restaurants": [...]
    }
  ]
}
"""
)

recommend_chain = prompt_recommend | llm | parser


# ---------- CHAIN 3: PRESENT ----------
prompt_present = ChatPromptTemplate.from_template(
    "Transform the following restaurant JSON into a concise Markdown city guide. "
    "For each city, include a heading and a table with columns: "
    "Restaurant, Cuisine, Vibe, Price, Must-try, Note. "
    "Below each table add three short bullet tips: 'When to book', 'Local tip', 'Late-night'.\n\n"
    "JSON:\n{recs_json}"
)

present_chain = prompt_present | llm | parser


# ---------- FOLLOW-UP CHAIN ----------
prompt_followup = ChatPromptTemplate.from_template(
"""
You are a senior food-travel curator specializing in real places in Ukraine.

You must update recommendations while preserving realism, specificity, and consistency of style.

CONTEXT:

User original trip brief:
{prefs}

Current recommendations JSON:
{recs}

User request:
{question}

Rules:
- You MUST return ONLY valid JSON
- Structure must stay identical to existing recommendations
- If user asks to "add" → append new restaurants without deleting existing ones
- If user asks to "replace" → modify only the relevant restaurants
- Do NOT invent generic placeholder places like "local cafe" — always use realistic names
- Prioritize real, well-known venues when possible (e.g. One Love Coffee, Black Honey, Baczewski, Dzyga, etc.)
- Respect dietary preferences, ambiance, and must_avoid strictly
- New places must feel consistent with the original guide quality (specific dishes, realistic vibes)

Return the updated full JSON.
"""
)

followup_chain = prompt_followup | llm | parser


def save_context(prefs: str, recs: str, guide: str) -> None:
    (CONTEXT_DIR / "preferences.json").write_text(prefs, encoding="utf-8")
    (CONTEXT_DIR / "recommendations.json").write_text(recs, encoding="utf-8")
    (CONTEXT_DIR / "guide.md").write_text(guide, encoding="utf-8")


def load_context():
    prefs = CONTEXT_DIR / "preferences.json"
    recs = CONTEXT_DIR / "recommendations.json"
    guide = CONTEXT_DIR / "guide.md"

    if prefs.exists() and recs.exists() and guide.exists():
        return (
            prefs.read_text(encoding="utf-8"),
            recs.read_text(encoding="utf-8"),
            guide.read_text(encoding="utf-8"),
            True
        )

    return None, None, None, False


def build_or_load_context(trip_brief: str):
    prefs_json, recs_json, markdown_guide, loaded = load_context()

    if loaded:
        print("Context loaded from files")
        return prefs_json, recs_json, markdown_guide

    print("🧠 Building context using LLM...")

    prefs_json = extract_chain.invoke({
        "text_input": trip_brief
    })

    recs_json = recommend_chain.invoke({
        "prefs": prefs_json
    })

    markdown_guide = present_chain.invoke({
        "recs_json": recs_json
    })

    save_context(prefs_json, recs_json, markdown_guide)

    print("Context saved to /context")
    return prefs_json, recs_json, markdown_guide


def run_followup(prefs_json: str, recs_json: str, question: str):
    return followup_chain.invoke({
        "prefs": prefs_json,
        "recs": recs_json,
        "question": question
    })


if __name__ == "__main__":

    trip_brief = (
        "We’ll be in Lviv and Ivano-Frankivsk for a long weekend in mid-December. "
        "We love cozy cafés, specialty coffee, modern Ukrainian cuisine, and bakeries. "
        "Prefer mid-range budget, romantic ambiance, and a couple spots with live music. "
        "Vegetarian-friendly options are a plus. Please avoid super tourist-trap places."
    )

    prefs_json, recs_json, markdown_guide = build_or_load_context(trip_brief)

    print("\n=== Parsed Preferences (JSON) ===")
    print(prefs_json)

    print("\n=== Recommendations (JSON) ===")
    print(recs_json)

    print("\n=== Markdown Guide ===")
    print(markdown_guide)

    # followup_result = run_followup(
    #     prefs_json,
    #     recs_json,
    #     "Add 2 vegetarian-friendly cafés in Lviv with live music"
    # )

    # print("\n=== Follow-up Result ===")
    # print(followup_result)