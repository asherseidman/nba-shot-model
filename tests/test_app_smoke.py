import sys
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP))


def start():
    return AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=30).run()


def footers(app):
    from ui import ATTRIBUTION

    return sum(c.value == ATTRIBUTION for c in app.caption)


def test_players_page():
    from data_loading import plain
    from ui import ATTRIBUTION, READING

    app = start()
    assert not app.exception
    assert [c.value for c in app.caption][:2] == [ATTRIBUTION, READING]
    assert footers(app) == 2  # under the title and in the footer
    assert app.selectbox(key="sort").value == "Name (A to Z)"
    table = app.table[0].value
    names = [plain(name) for name in table["Player"]]
    assert names == sorted(names)
    assert len(table) == 25
    assert any("interval" in c for c in table.columns)
    assert not any("rank" in c.lower() for c in table.columns)


def test_players_controls():
    app = start()
    app.selectbox(key="rows").set_value("All").run()
    assert len(app.table[0].value) > 50
    app.text_input(key="search").set_value("no such player").run()
    assert not app.exception and not app.table


@pytest.mark.parametrize("page", ["views/player_detail.py", "views/method.py"])
def test_other_pages(page):
    app = start().switch_page(page).run()
    assert not app.exception
    assert app.title[0].value != "Players"
    assert footers(app) == 1
