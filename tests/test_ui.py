"""Headless UI test with Streamlit's AppTest: chat, follow-up, not-found, sources, clear.   Run: pytest -q"""
from streamlit.testing.v1 import AppTest


def test_chat_flow():
    at = AppTest.from_file("../app.py", default_timeout=600).run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Employee Knowledge Assistant"

    at.chat_input[0].set_value("What is the leave policy?").run()
    at.chat_input[0].set_value("What about carry-forward?").run()
    at.chat_input[0].set_value("Who won the cricket world cup?").run()
    assert not at.exception, at.exception

    md = " ".join(m.value for m in at.markdown)
    assert "Leave_Policy.pdf" in md                                  # source citation shown
    assert any("could not find" in w.value for w in at.warning)      # not-found message
    assert len(at.session_state.messages) == 6                       # conversation history kept

    old_thread = at.session_state.thread_id
    next(b for b in at.button if "Clear" in b.label).click().run()
    assert at.session_state.messages == [] and at.session_state.thread_id != old_thread
