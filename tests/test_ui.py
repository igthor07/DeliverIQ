"""Render all pages without requiring an external browser."""
import pytest
from src.core import MOD,ROOT
from streamlit.testing.v1 import AppTest

@pytest.mark.skipif(not (MOD/'ready.txt').exists(),reason='Full fit required')
def test_views():
    ui=AppTest.from_file(str(ROOT/'app.py'),default_timeout=90)
    ui.run()
    assert not ui.exception
    options=ui.sidebar.radio[0].options
    for name in options:
        ui.sidebar.radio[0].set_value(name).run()
        assert not ui.exception, name
