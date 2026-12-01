from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from llm_agent.tool_youtube_transcript import YoutubeTranscriptTool


@pytest.mark.parametrize("value", [
    "dQw4w9WgXcQ", "https://youtu.be/dQw4w9WgXcQ?t=10",
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=abc",
    "https://youtube.com/shorts/dQw4w9WgXcQ",
    "https://youtube.com/embed/dQw4w9WgXcQ",
])
def test_video_id(value):
    assert YoutubeTranscriptTool.extract_video_id(value) == "dQw4w9WgXcQ"


@pytest.mark.parametrize("value", ["", "https://evil.test/watch?v=dQw4w9WgXcQ",
    "https://youtube.com.evil.test/watch?v=dQw4w9WgXcQ", "https://youtu.be/bad", None])
def test_invalid_url(value):
    with pytest.raises(ValueError):
        YoutubeTranscriptTool.extract_video_id(value)


def test_fetch_and_summary():
    api = Mock()
    api.fetch.return_value = [SimpleNamespace(text=" Первое предложение. "), SimpleNamespace(text="Второе.")]
    summary = Mock(return_value="Краткое изложение")
    tool = YoutubeTranscriptTool(api=api, summarizer=summary)
    assert "Краткое изложение" in tool.use("https://youtu.be/dQw4w9WgXcQ")
    api.fetch.assert_called_once_with("dQw4w9WgXcQ", languages=["ru", "en"])
    summary.assert_called_once_with("Первое предложение. Второе.")


def test_hierarchical_summary():
    summary = Mock(return_value="Сжатый текст.")
    tool = YoutubeTranscriptTool(api=Mock(), summarizer=summary, chunk_chars=100)
    assert tool.summarize("a" * 250) == "Сжатый текст."
    assert summary.call_count == 4
    assert all(len(call.args[0]) <= 100 for call in summary.call_args_list)


def test_errors():
    api = Mock()
    api.fetch.side_effect = RuntimeError("Субтитры отключены")
    tool = YoutubeTranscriptTool(api=api, summarizer=Mock())
    assert "Субтитры отключены" in tool.use("dQw4w9WgXcQ")
    api.fetch.side_effect = None
    api.fetch.return_value = []
    assert "пустые субтитры" in tool.use("dQw4w9WgXcQ")
    with pytest.raises(ValueError): tool.summarize("")


def test_ollama_transport():
    with patch("llm_agent.tool_youtube_transcript.requests.post") as post:
        post.return_value.json.return_value = {"message": {"content": "Итог"}}
        tool = YoutubeTranscriptTool(api=Mock())
        assert tool.summarize("Текст") == "Итог"
        assert post.call_args.kwargs["timeout"] == 180
        assert post.call_args.kwargs["json"]["stream"] is False


def test_agent_registration():
    from llm_agent.core_v2 import LLMAgent
    agent = LLMAgent(local=True)
    assert isinstance(agent.tools["youtube_transcript"], YoutubeTranscriptTool)
    with patch.object(agent, "_make_api_request", return_value={"choices": [{"message": {
        "content": '{"plan":[{"action":"youtube_transcript","input":"dQw4w9WgXcQ"}]}'}}]}):
        assert agent._ask_llm_for_plan("Перескажи видео")[0]["action"] == "youtube_transcript"
