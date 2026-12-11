# Sample output - demo transcript

LLM: Ollama llama3.2:3b (local) | documents: 7 | chunks: 25


## Conversation 1 - follow-up questions using memory

**User:** What is the leave policy?

*retrieval query: What is the leave policy? | candidates: 12 → reranked: 4 | groundedness: 100% | time: 4.02s*

**AI:** The leave policy allows for 24 days of paid annual leave per calendar year, with a maximum carry-forward of 10 unused days. Employees can also receive 12 days of paid sick leave per year, with maternity leave being 26 weeks of fully paid leave and paternity leave being 2 weeks of fully paid leave. Unpaid leave of up to 30 days may be granted in exceptional circumstances.

Sources:
- Leave_Policy.pdf

**User:** What about carry-forward?

*retrieval query: What is the carry-forward policy? | candidates: 12 → reranked: 2 | groundedness: 100% | time: 1.63s*

**AI:** Employees may carry forward a maximum of 10 unused annual leave days into the next calendar year. Carried-forward days must be used by 31 March of the following year, after which they lapse without encashment.

Sources:
- Leave_Policy.pdf

**User:** And sick leave?

*retrieval query: What is the policy on sick leave? | candidates: 12 → reranked: 2 | groundedness: 100% | time: 1.96s*

**AI:** Employees receive 12 days of paid sick leave per year. A medical certificate is required for sick leave longer than 2 consecutive days. Sick leave cannot be carried forward.

Sources:
- Leave_Policy.pdf


## Conversation 2 - questions answered from different documents

**User:** How do I reset my VPN password?

*retrieval query: How do I reset my VPN password? | candidates: 14 → reranked: 2 | groundedness: 100% | time: 1.98s*

**AI:** You can reset your VPN password through the self-service portal at it-help.nimbus.example or by calling the IT helpdesk on extension 4000.

Sources:
- IT_Security_Policy.pdf

**User:** What is the hotel limit for metro cities?

*retrieval query: What is the hotel limit for metro cities? | candidates: 13 → reranked: 1 | groundedness: 100% | time: 2.29s*

**AI:** The hotel accommodation limit for metro cities is INR 9,000 per night.

Sources:
- Travel_Policy.pdf

**User:** How many days do I have to submit an expense claim?

*retrieval query: How many days do I have to submit an expense claim? | candidates: 11 → reranked: 4 | groundedness: 100% | time: 4.33s*

**AI:** Expense claims must be submitted within 15 days of returning from travel through the Expense portal with original receipts.

Sources:
- Travel_Policy.pdf

**User:** What is the notice period after confirmation?

*retrieval query: What is the notice period after confirmation? | candidates: 11 → reranked: 1 | groundedness: 100% | time: 1.43s*

**AI:** The notice period after confirmation is 60 days.

Sources:
- Employee_Handbook.docx


## Conversation 3 - hallucination handling (not in the documents)

**User:** Who won the cricket world cup?

*retrieval query: Who won the cricket world cup? | candidates: 14 → reranked: 0 | groundedness: 0% | time: 0.49s*

**AI:** I could not find this information in the available company documents. Please contact HR (hr@nimbus.example) or the relevant team for help.

Sources: none (information not found)

**User:** What is the company's policy on pet insurance?

*retrieval query: What is the company's policy on pet insurance? | candidates: 12 → reranked: 0 | groundedness: 0% | time: 0.82s*

**AI:** I could not find this information in the available company documents. Please contact HR (hr@nimbus.example) or the relevant team for help.

Sources: none (information not found)
