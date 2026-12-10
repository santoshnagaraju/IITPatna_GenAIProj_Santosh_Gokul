"""Generate the fictional-company sample documents (PDF, DOCX, TXT, MD) into data/docs.

Company: Nimbus Technologies (fictional). Run:  python scripts/generate_sample_docs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "docs"

# Each document: (filename, title, [(heading, paragraph), ...])
DOCS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "Leave_Policy.pdf": ("Nimbus Technologies - Leave Policy", [
        ("1. Annual Leave", "Every full-time employee receives 24 days of paid annual leave per calendar year. Leave accrues at 2 days per month. New joiners receive a pro-rated entitlement based on their joining date."),
        ("2. Carry-Forward", "Employees may carry forward a maximum of 10 unused annual leave days into the next calendar year. Carried-forward days must be used by 31 March of the following year, after which they lapse without encashment."),
        ("3. Sick Leave", "Employees receive 12 days of paid sick leave per year. A medical certificate is required for sick leave longer than 2 consecutive days. Sick leave cannot be carried forward."),
        ("4. Maternity and Paternity Leave", "Maternity leave is 26 weeks of fully paid leave. Paternity leave is 2 weeks of fully paid leave and must be taken within 6 months of the child's birth or adoption."),
        ("5. Leave Application Process", "Leave must be requested through the HR portal at least 5 working days in advance for planned leave of more than 2 days. Your manager must approve the request. Emergency leave may be applied for retrospectively within 3 working days."),
        ("6. Public Holidays", "Nimbus Technologies observes 12 public holidays per year. The holiday calendar is published on the HR portal every December."),
        ("7. Unpaid Leave", "Unpaid leave of up to 30 days may be granted in exceptional circumstances with approval from the department head and HR."),
    ]),
    "Employee_Handbook.docx": ("Nimbus Technologies - Employee Handbook", [
        ("1. Working Hours", "Standard working hours are 9:30 AM to 6:30 PM, Monday to Friday, with a one-hour lunch break. Core collaboration hours are 11:00 AM to 4:00 PM."),
        ("2. Hybrid Work", "Employees may work remotely up to 3 days per week with manager approval. Employees must be reachable on Teams during core hours and attend the office on the 2 team anchor days."),
        ("3. Probation", "All new employees serve a probation period of 6 months. Performance is reviewed at the end of month 3 and month 6. Notice period during probation is 15 days."),
        ("4. Notice Period", "After confirmation, the notice period for resignation is 60 days. Managers and above have a notice period of 90 days. Notice can be shortened only with written approval from HR."),
        ("5. Performance Reviews", "Performance is reviewed twice a year, in June (mid-year) and December (annual). Ratings use a 5-point scale. Annual salary revisions are effective from 1 April."),
        ("6. Learning and Development", "Each employee has an annual learning budget of INR 50,000 for courses, certifications and conferences. Requests require manager approval and must be submitted through the HR portal."),
        ("7. Employee Referral Program", "Employees who refer a candidate that is hired and completes 6 months receive a referral bonus of INR 40,000."),
        ("8. Grievance Redressal", "Employees can raise a grievance with their manager, HR business partner, or anonymously through the Ethics Helpline. HR acknowledges grievances within 2 working days and resolves them within 15 working days."),
    ]),
    "IT_Security_Policy.pdf": ("Nimbus Technologies - IT and Information Security Policy", [
        ("1. Passwords", "Passwords must be at least 12 characters long and include upper case, lower case, a number and a symbol. Passwords expire every 90 days. Reuse of the last 5 passwords is not permitted."),
        ("2. Multi-Factor Authentication", "Multi-factor authentication (MFA) is mandatory for email, VPN and all cloud applications. Employees must register the Nimbus Authenticator app on their phone during onboarding."),
        ("3. VPN Usage", "The corporate VPN must be used when accessing internal systems from outside the office. VPN passwords can be reset through the self-service portal at it-help.nimbus.example or by calling the IT helpdesk on extension 4000."),
        ("4. Company Devices", "Laptops are refreshed every 3 years. Employees must not install unapproved software. Lost or stolen devices must be reported to the IT helpdesk within 2 hours."),
        ("5. Personal Devices (BYOD)", "Personal phones may access email only through the managed Nimbus Mail app. Personal laptops are not permitted to connect to the corporate network."),
        ("6. Data Classification", "Company data is classified as Public, Internal, Confidential or Restricted. Confidential and Restricted data must not be shared on personal email or personal cloud storage."),
        ("7. Reporting Security Incidents", "Suspected phishing, malware or data leaks must be reported to security@nimbus.example immediately. Do not click links or forward suspicious emails."),
    ]),
    "Travel_Policy.pdf": ("Nimbus Technologies - Travel and Expense Policy", [
        ("1. Approval", "All business travel requires prior approval from the reporting manager. International travel additionally requires department head approval at least 10 working days before travel."),
        ("2. Air Travel", "Domestic flights must be booked in economy class. International flights up to 6 hours are economy; flights longer than 6 hours may be booked in premium economy. Tickets must be booked through the corporate travel desk."),
        ("3. Hotel Accommodation", "Hotel stay limits per night are INR 6,000 for tier-2 cities, INR 9,000 for metro cities and USD 180 for international travel."),
        ("4. Daily Allowance", "Employees receive a meal allowance of INR 1,500 per day for domestic travel and USD 60 per day for international travel. Alcohol is not reimbursable."),
        ("5. Expense Claims", "Expense claims must be submitted within 15 days of returning from travel through the Expense portal with original receipts. Claims submitted after 30 days will not be reimbursed."),
        ("6. Local Conveyance", "Cab and local transport is reimbursed at actuals with receipts. Use of personal vehicles is reimbursed at INR 12 per kilometre."),
    ]),
    "Benefits_Guide.docx": ("Nimbus Technologies - Employee Benefits Guide", [
        ("1. Health Insurance", "All employees are covered by group health insurance with a sum insured of INR 5,00,000 for the employee, spouse and up to 2 children. Parents can be added by paying an additional premium."),
        ("2. Life and Accident Insurance", "Employees receive life insurance coverage of 3 times annual fixed salary and personal accident coverage of INR 20,00,000."),
        ("3. Provident Fund", "Both the employee and the company contribute 12% of basic salary to the Provident Fund. Gratuity is paid after 5 years of continuous service."),
        ("4. Wellness Allowance", "Employees can claim up to INR 12,000 per year for gym memberships, yoga classes, or mental wellness counselling."),
        ("5. Meal Cards and Internet", "Employees receive a meal card with INR 2,200 per month. Employees working remotely receive an internet reimbursement of INR 1,000 per month."),
        ("6. Employee Assistance Program", "A confidential Employee Assistance Program provides free counselling sessions, legal advice and financial planning. Call 1800-555-0199 any time."),
        ("7. Stock Options", "Employees at Level 5 and above are eligible for stock options which vest over 4 years with a 1-year cliff."),
    ]),
    "Code_of_Conduct.txt": ("Nimbus Technologies - Code of Conduct", [
        ("1. Respectful Workplace", "Nimbus Technologies has zero tolerance for harassment, discrimination or bullying based on gender, race, religion, age, disability, sexual orientation or any other protected characteristic."),
        ("2. Conflict of Interest", "Employees must disclose any personal or financial interest that may conflict with the company's interests to their manager and the Ethics Committee. Outside employment requires written approval from HR."),
        ("3. Gifts and Hospitality", "Employees must not accept gifts worth more than INR 2,000 from vendors, clients or partners. Gifts above this value must be declared and returned or handed to HR."),
        ("4. Confidentiality", "Employees must protect confidential company and client information during and after employment. Confidentiality obligations continue for 2 years after leaving the company."),
        ("5. Anti-Bribery", "Offering or accepting bribes in any form is strictly prohibited. Violations lead to immediate termination and may be reported to authorities."),
        ("6. Social Media", "Employees must not share confidential information on social media and must make it clear that personal opinions are their own and not those of Nimbus Technologies."),
        ("7. Reporting Violations", "Violations of this Code can be reported to the Ethics Helpline at ethics@nimbus.example or 1800-555-0123. Retaliation against anyone reporting in good faith is prohibited."),
    ]),
    "Company_FAQ.md": ("Nimbus Technologies - Company FAQ", [
        ("Where is the head office?", "The head office of Nimbus Technologies is located in Bengaluru, India. There are additional offices in Pune and Hyderabad."),
        ("How do I contact HR?", "Email hr@nimbus.example, raise a request on the HR portal, or call extension 2000 between 9:30 AM and 6:00 PM."),
        ("How do I contact the IT helpdesk?", "Call extension 4000 or email it-help@nimbus.example. The helpdesk is available 24x7 for critical issues and 8 AM to 8 PM for regular requests."),
        ("When is salary credited?", "Salary is credited on the last working day of every month. Payslips are available on the HR portal."),
        ("How do I get an employment verification letter?", "Raise a request on the HR portal under 'Letters and Certificates'. Letters are issued within 3 working days."),
        ("What is the dress code?", "The dress code is business casual. Formal attire is expected during client meetings. Casual wear is allowed on Fridays."),
        ("Is there a cafeteria?", "Yes. Subsidised meals are served at the Bengaluru and Pune offices between 12:30 PM and 2:30 PM."),
    ]),
}


def write_txt(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    lines = [title, "=" * len(title), ""]
    for h, p in sections:
        lines += [h, p, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_md(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    lines = [f"# {title}", ""]
    for h, p in sections:
        lines += [f"## {h}", "", p, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_docx(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    from docx import Document

    d = Document()
    d.add_heading(title, level=0)
    for h, p in sections:
        d.add_heading(h, level=1)
        d.add_paragraph(p)
    d.save(path)


def write_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = [Paragraph(title, styles["Title"]), Spacer(1, 12)]
    for h, p in sections:
        story += [Paragraph(h, styles["Heading2"]), Paragraph(p, styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(str(path), pagesize=A4).build(story)


WRITERS = {".txt": write_txt, ".md": write_md, ".docx": write_docx, ".pdf": write_pdf}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (title, sections) in DOCS.items():
        WRITERS[Path(name).suffix](OUT / name, title, sections)
        print("created", OUT / name)


if __name__ == "__main__":
    sys.exit(main())
