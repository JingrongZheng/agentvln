import unittest
from unittest.mock import AsyncMock

from agentvln.backends.go2 import Go2
from agentvln.contracts import Call
from agentvln.tools import Tools, register_help


class HelpTests(unittest.IsolatedAsyncioTestCase):
    async def test_opt_in_text_only(self):
        env = Go2()
        tools = Tools(env)
        self.assertNotIn("call_for_help", tools.names)
        reply = AsyncMock()
        register_help(tools, reply)
        for args in ({"message": " "}, {"chat": "other", "message": "hi"}):
            result = await tools.run(Call("call_for_help", args, "x"), None)
            self.assertEqual(result.data["status"], "rejected")
        reply.assert_not_awaited()
        result = await tools.run(Call("call_for_help", {"message": "请帮忙开门"}, "x"), None)
        reply.assert_awaited_once_with("请帮忙开门")
        self.assertEqual(result.data["status"], "help_requested")

    async def test_halt_failure_prevents_delivery(self):
        env = Go2()
        env.halt = AsyncMock(side_effect=RuntimeError("halt failed"))
        tools = Tools(env)
        reply = AsyncMock()
        register_help(tools, reply)
        with self.assertRaises(RuntimeError):
            await tools.run(Call("call_for_help", {"message": "请开门"}, "x"), None)
        reply.assert_not_awaited()
