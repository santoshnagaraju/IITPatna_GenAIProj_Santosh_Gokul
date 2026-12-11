"""LangChain prompt templates (query rewriting + grounded answering)."""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGE = (
    "I could not find this information in the available company documents. "
    "Please contact HR (hr@nimbus.example) or the relevant team for help."
)

# Query rewriting: turn a follow-up into a standalone search query using the chat history.
REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question so it can be understood without the chat history.\n"
     "Rules:\n"
     "- If the question is incomplete or refers to the earlier topic (for example \"what about carry-forward?\" "
     "or \"and sick leave?\"), add the missing topic from the history.\n"
     "- Keep every word of the question's own subject (if it says \"sick leave\", the result must be about sick leave).\n"
     "- If the question is already complete and names its own subject, return it EXACTLY unchanged. "
     "Never mix in unrelated earlier topics.\n"
     "- Do NOT answer the question. Output only the question, on one line."),
    MessagesPlaceholder("history"),
    ("human", "Latest question: {question}\n\nStandalone question:"),
])

# Grounded answering with conversation memory.
ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the Nimbus Technologies Employee Knowledge Assistant.\n"
     "Answer ONLY using the information in the CONTEXT. Rules:\n"
     "1. Do not use outside knowledge. Never guess or invent facts, numbers, dates or policies.\n"
     f"2. If the CONTEXT does not contain the answer, reply with exactly: {NOT_FOUND_TOKEN}\n"
     "3. Answer in one to four complete sentences (or a short bullet list). Quote numbers and limits exactly.\n"
     "4. Use the conversation history only to understand what the user refers to, not as a source of facts.\n"
     "5. Do not mention the CONTEXT or file names in the answer; sources are shown separately.\n"
     "6. Only state what the CONTEXT says. Do not comment on topics the CONTEXT does not cover."),
    MessagesPlaceholder("history"),
    ("human", "CONTEXT:\n{context}\n\nQUESTION:\n{question}\n\n"
              "Answer in one to four complete sentences, using only the CONTEXT."),
])
