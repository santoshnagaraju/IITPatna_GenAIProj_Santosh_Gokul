# Sample output

LLM: Ollama (llama3.2:3b) | files: 7 | chunks: 25


## Conversation 1 - follow-up using memory

**User:** What is the leave policy?

*(retrieval query: What is the leave policy?)*

**AI:** The leave policy at Nimbus Technologies includes:
- 24 days of paid annual leave per calendar year
- 12 days of paid sick leave per year
- 26 weeks of fully paid maternity leave
- 2 weeks of fully paid paternity leave
- 10 unused annual leave days that can be carried forward into the next calendar year
- Unpaid leave of up to 30 days may be granted in exceptional circumstances.

Sources:
- Leave_Policy.pdf

**User:** What about carry-forward?

*(retrieval query: What are the rules for carrying over unused annual leave?)*

**AI:** Employees may carry forward a maximum of 10 unused annual leave days into the next calendar year. Carried-forward days must be used by 31 March of the following year, after which they lapse without encashment.

Sources:
- Leave_Policy.pdf

**User:** And sick leave?

*(retrieval query: And sick leave?)*

**AI:** Employees receive 12 days of paid sick leave per year. Sick leave cannot be carried forward.

Sources:
- Leave_Policy.pdf


## Conversation 2 - different documents

**User:** How do I reset my VPN password?

*(retrieval query: How do I reset my VPN password?)*

**AI:** You can reset your VPN password through the self-service portal at it-help.nimbus.example or by calling the IT helpdesk on extension 4000.

Sources:
- IT_Security_Policy.pdf

**User:** What is the hotel limit for metro cities?

*(retrieval query: What is the hotel limit for metro cities?)*

**AI:** The hotel accommodation limit for metro cities is INR 9,000.

Sources:
- Travel_Policy.pdf

**User:** How many days do I have to submit an expense claim?

*(retrieval query: How many days do I have to submit an expense claim?)*

**AI:** Expense claims must be submitted within 15 days of returning from travel through the Expense portal with original receipts.

Sources:
- Travel_Policy.pdf
- Leave_Policy.pdf

**User:** What is the notice period after confirmation?

*(retrieval query: What is the notice period after confirmation?)*

**AI:** The notice period for resignation after confirmation is 60 days.

Sources:
- Employee_Handbook.docx


## Conversation 3 - hallucination handling (not in documents)

**User:** Who won the cricket world cup?

*(retrieval query: Who won the cricket world cup?)*

**AI:** I could not find this information in the available company documents. Please contact HR (hr@nimbus.example) or the relevant team for help.

Sources: none (information not found)

**User:** What is the company's policy on pet insurance?

*(retrieval query: What is the company's policy on pet insurance?)*

**AI:** I could not find this information in the available company documents. Please contact HR (hr@nimbus.example) or the relevant team for help.

Sources: none (information not found)
