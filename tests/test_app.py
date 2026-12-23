from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_app_loads_and_runs_bm25_search():
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["搜尋", "評估", "系統說明"]

    # SciFact is the default when downloaded; this test always uses the demo data.
    app.sidebar.selectbox[0].select("內建 Demo（小型資料）")
    app.run()

    example = next(item for item in app.selectbox if item.label == "範例查詢")
    example.select("Aspirin inhibits platelet aggregation")
    app.run()
    query_input = next(item for item in app.text_area if item.label == "科學主張或研究問題")
    assert query_input.value == "Aspirin inhibits platelet aggregation"

    search_method = next(item for item in app.selectbox if item.label == "檢索方法")
    search_method.select("BM25（字面檢索）")
    next(button for button in app.button if button.label == "搜尋相關論文").click()
    app.run()

    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["方法"] == "BM25"
    assert int(metrics["結果數"]) > 0
