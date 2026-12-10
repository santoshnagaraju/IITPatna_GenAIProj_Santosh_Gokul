"""Prompt templates. The answer prompt enforces grounding and a NOT_FOUND escape hatch."""

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGE = (
    "I could not find this information in the available company documents. "
    "Please contact HR (hr@nimbus.example) or the relevant team for help."
)

CONDENSE_PROMPT = """Rewrite the follow-up question so it can be understood without the chat history.
Rules:
- If the follow-up is incomplete or refers to the earlier topic (e.g. "what about carry-forward?", "and sick leave?", \
"how many days is it?"), add the missing topic from the history.
- Keep every word of the follow-up's own subject (if it says "sick leave", the result must be about sick leave).
- If the follow-up is already a complete question that names its own subject, return it EXACTLY unchanged. \
Never mix in unrelated earlier topics.
- Do NOT answer the question. Output only the question, on one line.

CHAT HISTORY:
{history}

FOLLOW-UP QUESTION: {question}

STANDALONE QUESTION:"""

SYSTEM_PROMPT = f"""You are the Nimbus Technologies Employee Knowledge Assistant.
Answer ONLY using the information in the CONTEXT section. Rules:
1. Do not use outside knowledge and never guess or invent facts, numbers, dates or policies.
2. If the CONTEXT does not contain the answer, reply with exactly: {NOT_FOUND_TOKEN}
3. Answer in one to four complete sentences (or a short bullet list). Quote numbers and limits exactly as written.
4. Use the conversation history only to understand what the user is referring to, not as a source of facts.
5. Do not mention the word CONTEXT or file names in the answer text; sources are shown separately.
6. Only state what the CONTEXT says. Do not comment on topics the CONTEXT does not cover."""

ANSWER_PROMPT = """CONTEXT:
{context}

QUESTION:
{question}"""
