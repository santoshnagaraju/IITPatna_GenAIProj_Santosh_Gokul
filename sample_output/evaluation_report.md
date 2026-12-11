# Evaluation report

LLM: Ollama llama3.2:3b (local) | documents: 7 | chunks: 25 | golden questions: 17

| Metric | Value |
|---|---|
| retrieval_hit_rate | 100% |
| citation_accuracy | 100% |
| answer_accuracy | 100% |
| not_found_accuracy | 100% |
| latency_avg | 1.14 s |
| latency_p95 | 1.93 s |
| RAGAS faithfulness | 0.92 |
| RAGAS context_recall | 0.81 |
| RAGAS judged | 21/28 |

RAGAS judge: Ollama llama3.2:3b (local). Judge calls that timed out or returned invalid JSON are skipped by RAGAS (21/28 judgements scored).

Average latency per pipeline stage (seconds):

| Stage | Seconds |
|---|---|
| rewrite_query | 0.016 |
| retrieve | 0.023 |
| rerank | 0.316 |
| generate | 0.502 |
| verify | 0.448 |
| save_turn | 0.001 |
| not_found | 0.002 |

## Per question

| Question | Found | Sources | Result |
|---|---|---|---|
| How many days of paid annual leave do employees get? | True | Leave_Policy.pdf | PASS |
| What about carry-forward? | True | Leave_Policy.pdf | PASS |
| When is a medical certificate needed for sick leave? | True | Leave_Policy.pdf | PASS |
| How long is maternity leave? | True | Leave_Policy.pdf | PASS |
| How many days per week can I work remotely? | True | Employee_Handbook.docx | PASS |
| What is the notice period after confirmation? | True | Employee_Handbook.docx | PASS |
| What is the annual learning budget? | True | Employee_Handbook.docx | PASS |
| How do I reset my VPN password? | True | IT_Security_Policy.pdf | PASS |
| How long must a password be? | True | IT_Security_Policy.pdf | PASS |
| What is the hotel limit for metro cities? | True | Travel_Policy.pdf | PASS |
| How many days do I have to submit an expense claim? | True | Travel_Policy.pdf | PASS |
| What is the health insurance sum insured? | True | Benefits_Guide.docx | PASS |
| What is the maximum value of a gift I can accept from a vendor? | True | Code_of_Conduct.txt | PASS |
| When is salary credited? | True | Company_FAQ.md | PASS |
| Who won the cricket world cup? | False | - | PASS |
| What is the company's policy on pet insurance? | False | - | PASS |
| What is the CEO's home address? | False | - | PASS |
