"""클라우드 API (app/cloud.py) 와 새 판 확인 (app/updater.py) 시험. 실제 서버에 연결하지 않고 가짜 SDK, 가짜 파일로.

  python -m unittest tests.test_cloud -v
"""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
import tempfile
import types
import unittest
import wave
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import cloud, updater  # noqa: E402
from app.config import Config  # noqa: E402


def _cfg(**kw) -> Config:
    c = Config()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


class _FakeClaudeStream:
    def __init__(self, pieces, stop="end_turn"):
        self.text_stream = iter(pieces)
        self._stop = stop

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return types.SimpleNamespace(stop_reason=self._stop)


class ClaudeTest(unittest.TestCase):
    def _llm(self, model, pieces=("안녕", "하세요"), stop="end_turn"):
        calls = []

        class Messages:
            def stream(self_inner, **kw):
                calls.append(("plain", kw))
                return _FakeClaudeStream(pieces, stop)

        class Beta:
            messages = types.SimpleNamespace(stream=lambda **kw: (calls.append(("beta", kw)),
                                                                  _FakeClaudeStream(pieces, stop))[1])

        fake = types.SimpleNamespace(messages=Messages(), beta=Beta())
        with mock.patch.object(cloud, "get_key", return_value="sk-ant-test"), \
                mock.patch.object(cloud, "_client", return_value=fake):
            llm = cloud.CloudLLM(_cfg(cloud_mt_provider="claude", cloud_mt_model=model), "mt")
        return llm, calls

    def test_streams_haiku_without_thinking(self):
        llm, calls = self._llm("")  # 비우면 기본 모델 (가장 싸고 빠른 claude-haiku-5-5)
        seen = []
        out = llm.chat("번역하라", "Hello", 64, on_partial=seen.append, history=[("Hi", "안녕")])
        self.assertEqual(out, "안녕하세요")
        self.assertEqual(seen, ["안녕", "안녕하세요"])  # 써지는 대로 자막에
        kind, kw = calls[0]
        self.assertEqual(kind, "plain")  # 서버 쪽 대체(beta) 없이
        self.assertEqual(kw["model"], "claude-haiku-5-5")
        self.assertNotIn("fallbacks", kw)
        self.assertEqual(kw["thinking"], {"type": "disabled"})  # 번역은 생각 없이
        self.assertEqual(kw["output_config"], {"effort": "low"})
        self.assertGreater(kw["max_tokens"], 64)
        self.assertEqual(kw["messages"][0], {"role": "user", "content": "Hi"})
        self.assertFalse(llm.previews)  # 미리 번역은 켰을 때만 (요금)

    def test_old_expensive_model_becomes_haiku_and_refusal_raises(self):
        llm, calls = self._llm("claude-opus-5-5", stop="refusal")  # 예전 판 설정
        with self.assertRaises(RuntimeError):
            llm.chat("s", "u", 32)
        self.assertEqual(calls[0][1]["model"], "claude-haiku-5-5")

    def test_summary_keeps_thinking_with_low_effort(self):
        calls = []
        fake = types.SimpleNamespace(messages=types.SimpleNamespace(
            stream=lambda **kw: (calls.append(kw), _FakeClaudeStream(("요약",)))[1]))
        with mock.patch.object(cloud, "get_key", return_value="k"), mock.patch.object(cloud, "_client", return_value=fake):
            cloud.CloudLLM(_cfg(cloud_summary_provider="claude"), "summary").chat("s", "u", 300)
        self.assertNotIn("thinking", calls[0])
        self.assertEqual(calls[0]["output_config"], {"effort": "low"})

    def test_stop_early(self):
        llm, _ = self._llm("", pieces=("a", "b", "c"))
        out = llm.chat("s", "u", 32, should_stop=lambda: True)
        self.assertEqual(out, "a")

    def test_no_key(self):
        with mock.patch.object(cloud, "get_key", return_value=""):
            with self.assertRaises(RuntimeError):
                cloud.CloudLLM(_cfg(), "mt")


class OpenAITest(unittest.TestCase):
    def test_responses_stream_and_reasoning_retry(self):
        calls = []

        def create(**kw):
            calls.append(kw)
            if "reasoning" in kw and len(calls) == 1:
                raise ValueError("Unsupported parameter: reasoning.effort")
            return iter([types.SimpleNamespace(type="response.created"),
                         types.SimpleNamespace(type="response.output_text.delta", delta="좋은 "),
                         types.SimpleNamespace(type="response.output_text.delta", delta="아침"),
                         types.SimpleNamespace(type="response.completed")])

        fake = types.SimpleNamespace(responses=types.SimpleNamespace(create=create))
        with mock.patch.object(cloud, "get_key", return_value="sk-test"), \
                mock.patch.object(cloud, "_client", return_value=fake):
            llm = cloud.CloudLLM(_cfg(cloud_summary_provider="openai"), "summary")
            out = llm.chat("요약하라", "회의 내용", 200)
        self.assertEqual(out, "좋은 아침")
        self.assertEqual(calls[0]["model"], "gpt-6-luna")
        self.assertEqual(calls[0]["reasoning"], {"effort": "low"})
        self.assertNotIn("reasoning", calls[1])  # 추론 정도를 받지 않는 모델이면 빼고 다시
        self.assertEqual(calls[1]["instructions"], "요약하라")


class GeminiTest(unittest.TestCase):
    def test_interactions_stream(self):
        calls = []

        def create(**kw):
            calls.append(kw)
            ev = lambda t: types.SimpleNamespace(event_type="step.delta", delta=types.SimpleNamespace(type="text", text=t))
            return iter([types.SimpleNamespace(event_type="interaction.created"), ev("여러분, "), ev("안녕하세요"),
                         types.SimpleNamespace(event_type="interaction.completed")])

        fake = types.SimpleNamespace(interactions=types.SimpleNamespace(create=create))
        with mock.patch.object(cloud, "get_key", return_value="AIza-test"), \
                mock.patch.object(cloud, "_client", return_value=fake):
            llm = cloud.CloudLLM(_cfg(cloud_mt_provider="gemini"), "mt")
            out = llm.chat("번역하라", "Hello everyone", 64, history=[("Hi", "안녕")])
        self.assertEqual(out, "여러분, 안녕하세요")
        kw = calls[0]
        self.assertEqual(kw["model"], "gemini-3.5-flash-lite")
        self.assertEqual(kw["generation_config"], {"thinking_level": "minimal"})  # 번역은 생각을 가장 적게
        self.assertTrue(kw["stream"])
        self.assertIn("Hello everyone", kw["input"])
        self.assertIn("Hi → 안녕", kw["input"])  # 앞 문장은 맥락으로

    def test_retry_without_thinking_level(self):
        """생각 정도를 받지 않는 모델(예: Gemma)이면 400 을 받고 빼고 다시 부른다."""
        calls = []

        def create(**kw):
            calls.append(kw)
            if "generation_config" in kw:
                raise RuntimeError("400 INVALID_ARGUMENT. Thinking level is not supported for this model.")
            return iter([types.SimpleNamespace(event_type="step.delta",
                                               delta=types.SimpleNamespace(type="text", text="안녕"))])

        fake = types.SimpleNamespace(interactions=types.SimpleNamespace(create=create))
        with mock.patch.object(cloud, "get_key", return_value="k"), mock.patch.object(cloud, "_client", return_value=fake):
            out = cloud.CloudLLM(_cfg(cloud_mt_provider="gemini", cloud_mt_model="gemini-3.1-flash-lite"), "mt").chat(
                "s", "Hi", 32)
        self.assertEqual(out, "안녕")
        self.assertEqual([c["model"] for c in calls], ["gemini-3.1-flash-lite"] * 2)
        self.assertNotIn("generation_config", calls[1])

    def test_other_errors_are_not_retried(self):
        calls = []

        def create(**kw):
            calls.append(kw)
            raise RuntimeError("503 UNAVAILABLE. high demand")

        fake = types.SimpleNamespace(interactions=types.SimpleNamespace(create=create))
        with mock.patch.object(cloud, "get_key", return_value="k"), mock.patch.object(cloud, "_client", return_value=fake):
            with self.assertRaises(RuntimeError):
                cloud.CloudLLM(_cfg(cloud_mt_provider="gemini"), "mt").chat("s", "Hi", 32)
        self.assertEqual(len(calls), 1)


class ModelChoiceTest(unittest.TestCase):
    def test_only_cheapest_fast_models(self):
        self.assertEqual(cloud.model_choices("claude", "mt"), ["claude-haiku-5-5"])
        self.assertEqual(cloud.model_choices("openai", "summary"), ["gpt-6-luna"])
        self.assertEqual(cloud.model_choices("openai", "stt"), ["gpt-transcribe"])
        self.assertEqual(cloud.model_choices("gemini", "mt"), ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])
        self.assertEqual(cloud.model_choices("claude", "stt"), [])
        for (prov, task), model in cloud.DEFAULT_MODELS.items():
            self.assertEqual(cloud.model_choices(prov, task)[0], model)
            self.assertTrue(cloud.model_note(model, task))  # 설정 창에 요금이 보인다

    def test_old_settings_are_coerced(self):
        for prov, task, old, want in (("claude", "summary", "claude-opus-5-5", "claude-haiku-5-5"),
                                      ("openai", "mt", "gpt-6.1-terra", "gpt-6-luna"),
                                      ("openai", "stt", "gpt-live-transcribe", "gpt-transcribe"),
                                      ("gemini", "summary", "gemini-4-carbon", "gemini-3.5-flash-lite"),
                                      ("gemini", "stt", "gemini-4-hydrogen", "gemini-3.5-flash-lite"),
                                      ("gemini", "mt", "gemini-3.1-flash-lite", "gemini-3.1-flash-lite")):
            cfg = _cfg(**{f"cloud_{task}_provider": prov, f"cloud_{task}_model": old})
            self.assertEqual(cloud.model_for(cfg, task), (prov, want))


class CloudSTTTest(unittest.TestCase):
    def test_wav_bytes(self):
        data = cloud.wav_bytes(np.zeros(1600, np.float32) + 0.5)
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()), (1, 2, 16000, 1600))

    def test_openai_transcribe(self):
        calls = []
        fake = types.SimpleNamespace(audio=types.SimpleNamespace(transcriptions=types.SimpleNamespace(
            create=lambda **kw: (calls.append(kw), types.SimpleNamespace(text=" Good morning. "))[1])))
        with mock.patch.object(cloud, "get_key", return_value="sk"), mock.patch.object(cloud, "_client", return_value=fake):
            stt = cloud.CloudSTT(_cfg(cloud_stt_provider="openai"))
            text = stt.generate(np.zeros(16000, np.float32), "en", "LiDAR, SimLingo")
        self.assertEqual(text, "Good morning.")
        self.assertEqual(calls[0]["model"], "gpt-transcribe")
        self.assertEqual(calls[0]["language"], "en")
        self.assertEqual(calls[0]["prompt"], "LiDAR, SimLingo")
        self.assertEqual(calls[0]["file"][2], "audio/wav")

    def test_gemini_transcribe_and_auto_language(self):
        calls = []
        fake = types.SimpleNamespace(interactions=types.SimpleNamespace(
            create=lambda **kw: (calls.append(kw), types.SimpleNamespace(output_text="안녕하세요"))[1]))
        with mock.patch.object(cloud, "get_key", return_value="k"), mock.patch.object(cloud, "_client", return_value=fake):
            stt = cloud.CloudSTT(_cfg(cloud_stt_provider="gemini"))
            self.assertEqual(stt.generate(np.zeros(16000, np.float32), "auto", ""), "안녕하세요")
        self.assertEqual(calls[0]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(calls[0]["generation_config"], {"thinking_level": "minimal"})
        items = calls[0]["input"]
        self.assertEqual(items[1]["type"], "audio")
        self.assertEqual(items[1]["mime_type"], "audio/wav")
        self.assertNotIn("(", items[0]["text"].split(".")[0])  # 자동이면 언어를 정하지 않는다

    def test_claude_cannot_transcribe(self):
        with self.assertRaises(RuntimeError):
            cloud.CloudSTT(_cfg(cloud_stt_provider="claude"))

    def test_speech_recognizer_uses_cloud_engine(self):
        from app.stt import SpeechRecognizer

        engine = mock.Mock()
        engine.generate.return_value = "Hello there."
        with mock.patch.object(cloud, "CloudSTT", return_value=engine):
            stt = SpeechRecognizer(_cfg(stt_device="CLOUD", source_language="en"))
            res = stt.transcribe(np.zeros(16000 * 2, np.float32) + 0.01)
        self.assertEqual(res.text, "Hello there.")


class KeyTest(unittest.TestCase):
    def test_env_fallback_and_saved_first(self):
        store = {}
        kr = types.SimpleNamespace(get_password=lambda s, p: store.get(p),
                                   set_password=lambda s, p, k: store.__setitem__(p, k),
                                   delete_password=lambda s, p: store.pop(p))
        with mock.patch.object(cloud, "_keyring", return_value=kr), \
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "env-key"}, clear=False):
            self.assertEqual(cloud.get_key("gemini"), "env-key")
            self.assertEqual(cloud.key_source("gemini"), "env")
            cloud.set_key("gemini", " saved-key ")
            self.assertEqual(cloud.get_key("gemini"), "saved-key")
            self.assertEqual(cloud.key_source("gemini"), "saved")
            cloud.set_key("gemini", "")  # 지우기
            self.assertEqual(cloud.get_key("gemini"), "env-key")
        self.assertEqual(cloud.mask("sk-ant-api03-abcdefghijklmnop"), "sk-ant-…mnop")


class TranslatorCloudTest(unittest.TestCase):
    def test_translator_and_previews_off(self):
        from app.translator import Translator

        llm = mock.Mock(fast=True, external=True, label="Claude claude-opus-5-5", previews=False)
        with mock.patch.object(cloud, "CloudLLM", return_value=llm):
            t = Translator(_cfg(mt_device="CLOUD"), device="CLOUD")
        self.assertIs(t.llm, llm)
        self.assertFalse(t.previews)
        self.assertTrue(t.external)


# ====================================================================== 실제 SDK + 가짜 서버
def _sse(events: list[tuple[str, dict]]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n" for name, data in events).encode()


class _FakeAPI:
    """세 회사 API 의 응답 모양을 흉내 내는 작은 HTTP 서버 (스트리밍 포함). 받은 요청을 기록한다."""

    def __init__(self):
        import http.server
        import threading

        self.requests: list[tuple[str, dict | bytes]] = []
        api = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):  # noqa: N802  모델 목록
                api.requests.append((self.path, b""))
                if "/v1/models" in self.path and self.headers.get("anthropic-version"):
                    body = {"data": [{"id": "claude-opus-5-5", "type": "model", "display_name": "x",
                                      "created_at": "2026-01-01T00:00:00Z"}], "has_more": False,
                            "first_id": "claude-opus-5-5", "last_id": "claude-opus-5-5"}
                else:
                    body = {"object": "list", "data": [{"id": "gpt-6.1-terra", "object": "model", "created": 0,
                                                        "owned_by": "openai"}]}
                self._send(200, "application/json", json.dumps(body).encode())

            def do_POST(self):  # noqa: N802
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                path = self.path
                try:
                    body = json.loads(raw)
                except ValueError:
                    body = raw
                api.requests.append((path, body))
                if path.startswith("/v1/messages"):
                    events = [("message_start", {"type": "message_start", "message": {
                        "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": [],
                        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 9, "output_tokens": 1}}}),
                        ("content_block_start", {"type": "content_block_start", "index": 0,
                                                 "content_block": {"type": "text", "text": ""}})]
                    for piece in ("여러분, ", "좋은 아침입니다."):
                        events.append(("content_block_delta", {"type": "content_block_delta", "index": 0,
                                                               "delta": {"type": "text_delta", "text": piece}}))
                    events += [("content_block_stop", {"type": "content_block_stop", "index": 0}),
                               ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn",
                                                                                     "stop_sequence": None},
                                                  "usage": {"output_tokens": 6}}),
                               ("message_stop", {"type": "message_stop"})]
                    self._send(200, "text/event-stream", _sse(events))
                elif path.startswith("/v1/responses"):
                    resp = {"id": "resp_1", "object": "response", "created_at": 0, "status": "in_progress",
                            "model": body["model"], "output": [], "parallel_tool_calls": True, "tool_choice": "auto",
                            "tools": []}
                    events = [("response.created", {"type": "response.created", "sequence_number": 0, "response": resp})]
                    for i, piece in enumerate(("좋은 ", "아침입니다.")):
                        events.append(("response.output_text.delta", {
                            "type": "response.output_text.delta", "sequence_number": i + 1, "item_id": "m1",
                            "output_index": 0, "content_index": 0, "delta": piece, "logprobs": []}))
                    events.append(("response.completed", {"type": "response.completed", "sequence_number": 9,
                                                          "response": {**resp, "status": "completed"}}))
                    self._send(200, "text/event-stream", _sse(events))
                elif path.startswith("/v1/audio/transcriptions"):
                    self._send(200, "application/json", json.dumps({"text": "Good morning, everyone."}).encode())
                elif "/interactions" in path:
                    if isinstance(body, dict) and body.get("stream"):
                        events = [("interaction.created", {"event_type": "interaction.created",
                                                           "interaction": {"id": "i1", "status": "in_progress"}})]
                        for piece in ("안녕", "하세요"):
                            events.append(("step.delta", {"event_type": "step.delta", "index": 0,
                                                          "delta": {"type": "text", "text": piece}}))
                        events.append(("interaction.completed", {"event_type": "interaction.completed",
                                                                 "interaction": {"id": "i1", "status": "completed"}}))
                        self._send(200, "text/event-stream", _sse(events))
                    else:
                        out = {"id": "i2", "status": "completed", "steps": [
                            {"type": "model_output", "content": [{"type": "text", "text": "Hello there."}]}]}
                        self._send(200, "application/json", json.dumps(out).encode())
                else:
                    self._send(404, "application/json", b"{}")

            def _send(self, code, ctype, data):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def _have_sdks() -> bool:
    try:
        import anthropic  # noqa: F401
        import openai  # noqa: F401
        from google import genai  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_have_sdks(), "anthropic, openai, google-genai 가 설치되어 있어야 함")
class RealSDKFakeServerTest(unittest.TestCase):
    """실제 SDK 가 보내는 요청과 스트리밍 응답 읽기를 가짜 서버로 끝까지 확인 (인터넷, 키 없이)."""

    def setUp(self):
        self.api = _FakeAPI()
        env = {"ANTHROPIC_BASE_URL": self.api.url, "OPENAI_BASE_URL": self.api.url + "/v1",
               "GOOGLE_GEMINI_BASE_URL": self.api.url}
        self.env = mock.patch.dict("os.environ", env)
        self.env.start()
        self.keys = mock.patch.object(cloud, "get_key", return_value="test-key")
        self.keys.start()

    def tearDown(self):
        self.keys.stop()
        self.env.stop()
        self.api.close()

    def test_claude_translation_stream(self):
        llm = cloud.CloudLLM(_cfg(cloud_mt_provider="claude"), "mt")
        seen = []
        self.assertEqual(llm.chat("번역하라", "Good morning, everyone.", 64, on_partial=seen.append),
                         "여러분, 좋은 아침입니다.")
        self.assertEqual(seen[0], "여러분, ")
        path, body = self.api.requests[-1]
        self.assertTrue(path.startswith("/v1/messages"))
        self.assertEqual(body["model"], "claude-haiku-5-5")
        self.assertNotIn("fallbacks", body)
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["output_config"], {"effort": "low"})
        self.assertTrue(body["stream"])

    def test_openai_summary_stream_and_transcribe(self):
        llm = cloud.CloudLLM(_cfg(cloud_summary_provider="openai"), "summary")
        self.assertEqual(llm.chat("요약하라", "회의", 200), "좋은 아침입니다.")
        body = self.api.requests[-1][1]
        self.assertEqual(body["model"], "gpt-6-luna")
        self.assertEqual(body["reasoning"], {"effort": "low"})
        self.assertEqual(body["instructions"], "요약하라")
        stt = cloud.CloudSTT(_cfg(cloud_stt_provider="openai"))
        self.assertEqual(stt.generate(np.zeros(16000, np.float32), "en", "LiDAR"), "Good morning, everyone.")
        path, raw = self.api.requests[-1]
        self.assertTrue(path.startswith("/v1/audio/transcriptions"))
        self.assertIn(b"gpt-transcribe", raw)
        self.assertIn(b"RIFF", raw)  # WAV 가 그대로 올라갔다

    def test_gemini_translation_stream_and_transcribe(self):
        llm = cloud.CloudLLM(_cfg(cloud_mt_provider="gemini"), "mt")
        self.assertEqual(llm.chat("번역하라", "Hello", 64), "안녕하세요")
        path, body = self.api.requests[-1]
        self.assertIn("/interactions", path)
        self.assertEqual(body["model"], "gemini-3.5-flash-lite")
        self.assertEqual(body["generation_config"], {"thinking_level": "minimal"})
        stt = cloud.CloudSTT(_cfg(cloud_stt_provider="gemini"))
        self.assertEqual(stt.generate(np.zeros(16000, np.float32), "en", ""), "Hello there.")
        body = self.api.requests[-1][1]
        # SDK 가 글과 소리를 한 user_input 단계로 묶어 보낸다
        items = body["input"][0]["content"] if body["input"][0].get("type") == "user_input" else body["input"]
        self.assertEqual([i["type"] for i in items], ["text", "audio"])
        self.assertEqual(items[1]["mime_type"], "audio/wav")
        self.assertEqual(body["generation_config"], {"thinking_level": "minimal"})

    def test_list_models(self):
        self.assertEqual(cloud.list_models("claude", "k"), ["claude-opus-5-5"])
        self.assertEqual(cloud.list_models("openai", "k"), ["gpt-6.1-terra"])


# ====================================================================== 새 판
def _release_json(version="9.9.0", sha=""):
    return {"tag_name": f"v{version}", "html_url": "https://example/rel", "body": "## 바뀐 점\n- **좋아짐**",
            "assets": [{"name": f"LiveTranslator-{version}-Setup.exe", "browser_download_url": "https://e/x.exe",
                        "digest": f"sha256:{sha or 'ab' * 32}", "size": 10},
                       {"name": f"LiveTranslator-{version}-macOS-arm64.zip", "browser_download_url": "https://e/m.zip",
                        "digest": "sha256:" + "cd" * 32, "size": 20},
                       {"name": f"LiveTranslator-{version}-linux-x64.tar.gz", "browser_download_url": "https://e/l.tgz",
                        "digest": "sha256:" + "ef" * 32, "size": 30}]}


class UpdaterTest(unittest.TestCase):
    def test_versions(self):
        self.assertTrue(updater.is_newer("1.2.0", "1.1.1"))
        self.assertTrue(updater.is_newer("v1.10", "1.9.9"))
        self.assertFalse(updater.is_newer("1.1.1", "1.1.1"))
        self.assertFalse(updater.is_newer("1.0.9", "1.1"))

    def test_asset_per_platform(self):
        for plat, name, sha in (("win32", "Setup.exe", "ab"), ("darwin", "macOS-arm64.zip", "cd"),
                                ("linux", "linux-x64.tar.gz", "ef")):
            rel = updater.parse_release(_release_json(), plat)
            self.assertTrue(rel.asset_name.endswith(name), plat)
            self.assertEqual(rel.asset_sha256, sha * 32)
        self.assertEqual(rel.version, "9.9.0")

    def test_check_only_newer(self):
        with mock.patch.object(updater, "_get_json", return_value=_release_json("1.0.0")), \
                mock.patch.object(updater, "_mark_checked"):
            self.assertIsNone(updater.check("1.1.1"))
        with mock.patch.object(updater, "_get_json", return_value=_release_json("1.2.0")), \
                mock.patch.object(updater, "_mark_checked"):
            self.assertEqual(updater.check("1.1.1").version, "1.2.0")

    def test_download_verifies_sha256(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "asset.bin"
            src.write_bytes(b"live translator")
            good = hashlib.sha256(src.read_bytes()).hexdigest()
            rel = updater.Release("9.9.0", "v9.9.0", "", "", "LiveTranslator-9.9.0-Setup.exe", src.as_uri(), good,
                                  src.stat().st_size)
            with mock.patch.object(updater, "UPDATE_DIR", Path(d) / "update"):
                seen = []
                path = updater.download(rel, progress=seen.append)
                self.assertEqual(path.read_bytes(), b"live translator")
                self.assertEqual(seen[-1], 1.0)
                rel.asset_sha256 = "00" * 32  # 바뀐 파일은 쓰지 않는다
                with self.assertRaises(RuntimeError):
                    updater.download(rel)

    def test_unpack_keeps_exec_bit(self):
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "LiveTranslator-9.9.0-macOS-arm64.zip"
            with zipfile.ZipFile(z, "w") as zf:
                info = zipfile.ZipInfo("LiveTranslator-9.9.0-macOS-arm64/install.sh")
                info.create_system = 3
                info.external_attr = (0o100755) << 16
                zf.writestr(info, "#!/bin/bash\necho hi\n")
            folder = updater._unpack(z)
            self.assertTrue((folder / "install.sh").exists())
            t = Path(d) / "LiveTranslator-9.9.0-linux-x64.tar.gz"
            with tarfile.open(t, "w:gz") as tf:
                data = b"#!/bin/bash\n"
                info = tarfile.TarInfo("LiveTranslator-9.9.0-linux-x64/install.sh")
                info.size, info.mode = len(data), 0o755
                tf.addfile(info, io.BytesIO(data))
            self.assertTrue((updater._unpack(t) / "install.sh").exists())

    def test_notes_excerpt(self):
        text = updater.notes_excerpt("![그림](x.png)\n## 바뀐 점\n- **좋아짐**: [README](u) 5\\~20GB")
        self.assertNotIn("![", text)
        self.assertIn("좋아짐", text)
        self.assertIn("5~20GB", text)

    def test_due(self):
        with tempfile.TemporaryDirectory() as d:
            stamp = Path(d) / "s.json"
            with mock.patch.object(updater, "_STAMP", stamp):
                self.assertTrue(updater.due())
                stamp.write_text(json.dumps({"checked": __import__("time").time()}))
                self.assertFalse(updater.due())


if __name__ == "__main__":
    unittest.main()
