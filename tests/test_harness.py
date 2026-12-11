"""Tests for declarative HarnessRouter, audio-input guard, and XiaoAI dialog suppression."""

import importlib.util
import os
import unittest
from pathlib import Path

from core.services.harness import HarnessRouter
from core.utils.base import is_audio_input_enabled


SAMPLE_HARNESS_CONFIG = {
    "enabled": True,
    "fallback_to_before_wakeup": False,
    "sticky_window_seconds": 0,
    "aliases": {
        "friday": [
            "星期五",
            "friday",
            "弗莱迪",
            "福莱迪",
            "管家",
            "克劳德",
            "claude",
        ],
    },
    "rules": [
        {
            "name": "enter_friday_chat",
            "priority": 100,
            "match": {
                "exact": [
                    "{friday}",
                    "你好{friday}",
                    "{friday}你好",
                    "{friday}同学",
                    "召唤{friday}",
                    "叫{friday}",
                    "叫一下{friday}",
                    "找{friday}",
                    "找一下{friday}",
                    "呼叫{friday}",
                    "唤醒{friday}",
                    "切换{friday}",
                    "切换到{friday}",
                ],
            },
            "backend": "claude",
            "action": "enter_conversation",
            "ack_text": "我在",
        },
        {
            "name": "friday_fire_and_forget",
            "priority": 90,
            "match": {
                "prefixes": [
                    "留言给{friday}",
                    "记一下给{friday}",
                    "备忘给{friday}",
                ],
            },
            "strip_prefix": True,
            "min_payload_chars": 1,
            "empty_payload_action": "passthrough",
            "backend": "claude",
            "action": "fire_and_forget",
            "ack_text": "已转达",
        },
        {
            "name": "friday_dispatch_and_chat",
            "priority": 80,
            "match": {
                "prefixes": [
                    "帮我让{friday}",
                    "帮我叫{friday}",
                    "帮我问一下{friday}",
                    "帮我问下{friday}",
                    "帮我问{friday}",
                    "帮我告诉{friday}",
                    "帮我转告{friday}",
                    "帮我找{friday}",
                    "让{friday}",
                    "叫{friday}",
                    "请{friday}",
                    "找{friday}",
                    "问一下{friday}",
                    "问下{friday}",
                    "问{friday}",
                    "告诉{friday}",
                    "转告{friday}",
                    "跟{friday}说",
                    "对{friday}说",
                ],
                "regex": [
                    r"^(?:{friday})[\s，,：:、]*(?P<payload>(?:帮我|给我|请|查一下|查下|查一查|查查|看一下|看下|看看|告诉我|总结|分析|整理|提醒|记录|搜索|搜一下|搜下|检查|执行|运行|打开|关闭|重启|写|算|翻译|解释|说说|聊聊|问个|现在|今天|明天|刚才|怎么|为什么|啥|什么).+)$",
                    r"^(?:{friday})[，,：:]+\s*(?P<payload>.+)$",
                    r"^(?:friday|claude|弗莱迪|福莱迪|克劳德|管家)\s+(?P<payload>.+)$",
                ],
            },
            "exclude_regex": [
                r"^星期五(?:的|是|有|没|几|去|要|会|能|可以|下雨|下雪|晴|阴|冷|热|天气|温度|气温|限号|放假|上班|加班|早上|上午|中午|下午|晚上|傍晚|凌晨|那天|这天|那晚|前后)",
            ],
            "strip_prefix": True,
            "min_payload_chars": 1,
            "empty_payload_action": "enter_conversation",
            "empty_ack_text": "我在",
            "backend": "claude",
            "action": "dispatch_and_chat",
            "ack_sound": False,
        },
    ],
}


class HarnessRouterTest(unittest.TestCase):
    def setUp(self):
        HarnessRouter.refresh_from_config(SAMPLE_HARNESS_CONFIG)

    def test_exact_enter_conversation(self):
        for utterance in [
            "星期五",
            "Friday",
            "你好 Friday",
            "召唤星期五",
            "弗莱迪",
            "叫管家",
            "克劳德",
            "Claude。",
        ]:
            d = HarnessRouter.match(utterance, record_stats=False)
            self.assertTrue(d.matched, utterance)
            self.assertEqual(d.rule_name, "enter_friday_chat", utterance)
            self.assertEqual(d.backend, "claude", utterance)
            self.assertEqual(d.action, "enter_conversation", utterance)
            self.assertEqual(d.ack_text, "我在", utterance)

    def test_one_sentence_dispatch_and_chat(self):
        cases = [
            ("让星期五帮我查一下今天的日程", "帮我查一下今天的日程"),
            ("让 Friday 看看 mini-server 状态", "看看 mini-server 状态"),
            ("让弗莱迪帮我整理笔记", "帮我整理笔记"),
            ("帮我问克劳德现在几点", "现在几点"),
            ("问一下 Claude 刚才的任务好了没", "刚才的任务好了没"),
            ("告诉管家明天早上提醒我开会", "明天早上提醒我开会"),
            ("星期五帮我查下美股", "帮我查下美股"),
            ("星期五，美股怎么样了", "美股怎么样了"),
            ("Friday check server health", "check server health"),
            ("Claude 解释一下刚才的报错", "解释一下刚才的报错"),
            ("让星期五查一下星期五的天气", "查一下星期五的天气"),
        ]
        for utterance, expected_payload in cases:
            d = HarnessRouter.match(utterance, record_stats=False)
            self.assertTrue(d.matched, utterance)
            self.assertEqual(d.rule_name, "friday_dispatch_and_chat", utterance)
            self.assertEqual(d.action, "dispatch_and_chat", utterance)
            self.assertEqual(d.payload, expected_payload, utterance)

    def test_natural_date_and_normal_xiaoai_passthrough(self):
        for utterance in [
            "星期五的天气怎么样",
            "星期五天气怎么样",
            "星期五是几号",
            "星期五几号",
            "星期五有雨吗",
            "星期五下雨吗",
            "星期五晚上吃什么",
            "星期五上午九点提醒我开会",
            "星期五放假吗",
            "开灯",
            "客厅空调调到25度",
            "明天天气怎么样",
            "播放周杰伦的歌",
            "定一个明天八点的闹钟",
            "claudette 帮我查一下",
            "fridays are great",
        ]:
            d = HarnessRouter.match(utterance, record_stats=False)
            self.assertFalse(d.matched, f"Unexpected match for {utterance!r}: {d}")
            self.assertEqual(d.action, "passthrough", utterance)

    def test_empty_payload_downgrades_to_enter_conversation(self):
        d = HarnessRouter.match("让星期五", record_stats=False)
        self.assertTrue(d.matched)
        self.assertEqual(d.action, "enter_conversation")
        self.assertTrue(d.downgraded)
        self.assertEqual(d.ack_text, "我在")

    def test_fire_and_forget(self):
        d = HarnessRouter.match("留言给星期五明天记得续费域名", record_stats=False)
        self.assertTrue(d.matched)
        self.assertEqual(d.action, "fire_and_forget")
        self.assertEqual(d.payload, "明天记得续费域名")
        self.assertEqual(d.ack_text, "已转达")

    def test_audio_input_env_helper(self):
        orig = os.environ.get("AUDIO_INPUT_ENABLE")
        try:
            os.environ["AUDIO_INPUT_ENABLE"] = "false"
            self.assertFalse(is_audio_input_enabled())
            os.environ["AUDIO_INPUT_ENABLE"] = "0"
            self.assertFalse(is_audio_input_enabled())
            os.environ["AUDIO_INPUT_ENABLE"] = "true"
            self.assertTrue(is_audio_input_enabled())
            os.environ.pop("AUDIO_INPUT_ENABLE", None)
            self.assertTrue(is_audio_input_enabled())
        finally:
            if orig is None:
                os.environ.pop("AUDIO_INPUT_ENABLE", None)
            else:
                os.environ["AUDIO_INPUT_ENABLE"] = orig

    def test_suppress_dialog_force_bypasses_debounce(self):
        import asyncio
        from unittest.mock import AsyncMock, patch
        from core.xiaoai import XiaoAI

        mock_speaker = AsyncMock()
        mock_speaker.run_shell = AsyncMock(return_value="")

        async def _run():
            XiaoAI._suppressed_dialog_ids.clear()
            XiaoAI._suppressed_dialog_last_attempt.clear()
            with patch.object(XiaoAI, "speaker", mock_speaker):
                # 1. Initial suppression at is_final=True
                await XiaoAI._suppress_dialog("dlg-1", "Harness 路由")
                self.assertEqual(mock_speaker.run_shell.await_count, 1)
                first_cmd = mock_speaker.run_shell.await_args_list[0].args[0]
                self.assertIn("player_wakeup", first_cmd)
                self.assertIn("pnshelper", first_cmd)

                # 2. Non-forced Nlp event 10ms later is debounced
                await XiaoAI._suppress_dialog("dlg-1", "Nlp.Response", force=False)
                self.assertEqual(mock_speaker.run_shell.await_count, 1)

                # 3. Forced SpeechSynthesizer.Speak after 30ms bypasses 150ms debounce
                await asyncio.sleep(0.03)
                await XiaoAI._suppress_dialog("dlg-1", "SpeechSynthesizer.Speak", force=True)
                self.assertEqual(mock_speaker.run_shell.await_count, 2)
                second_cmd = mock_speaker.run_shell.await_args_list[1].args[0]
                self.assertIn("player_wakeup", second_cmd)
                self.assertNotIn("pnshelper", second_cmd)

        asyncio.run(_run())

    def test_live_butler_config_if_present(self):
        cfg_path = Path("/Users/jack/services/ai-butler/config.py")
        if not cfg_path.is_file():
            return
        spec = importlib.util.spec_from_file_location("ai_butler_cfg_test", str(cfg_path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        HarnessRouter.refresh_from_config(mod.APP_CONFIG["harness"])
        self.assertTrue(HarnessRouter.match("让星期五帮我查下日志", record_stats=False).matched)
        self.assertFalse(HarnessRouter.match("星期五的天气怎么样", record_stats=False).matched)


if __name__ == "__main__":
    unittest.main()
