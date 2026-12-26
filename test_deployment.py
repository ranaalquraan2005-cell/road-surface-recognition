from streamlit.testing.v1 import AppTest


def test_cloud_app_starts():
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60).run()
    assert not app.exception
    assert app.title[0].value == "Road Surface Condition Recognition"
