import argparse
import asyncio
import os
import sys

from agentscope.agent import Agent
from agentscope.credential import DashScopeCredential
from agentscope.event import (
    ReplyEndEvent,
    ReplyFinishedReason,
    TextBlockDeltaEvent,
    TextBlockStartEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
)
from agentscope.message import Msg, UserMsg
from agentscope.model import DashScopeChatModel
from agentscope.tool import Bash, Edit, Read, Toolkit, Write


async def run_reply_example(agent: Agent, user_msg: Msg) -> None:
    """等待完整的回复消息，再一次性打印其中的文本。"""
    reply_msg = await agent.reply(user_msg)
    print(reply_msg.get_text_content())


async def run_stream_example(agent: Agent, user_msg: Msg) -> None:
    """一边接收回复事件，一边打印新到达的文本。"""
    has_text = False
    async for event in agent.reply_stream(user_msg):
        match event:
            case TextBlockStartEvent(continues_text=False) if has_text:
                print(flush=True)
            case TextBlockDeltaEvent(delta=delta):
                # delta 只包含这次新增的文本；不换行，立即显示。
                print(delta, end="", flush=True)
                has_text = has_text or bool(delta)
            case ToolCallStartEvent(tool_call_id=call_id, tool_call_name=name):
                print(f"[工具调用 {call_id}] {name}", file=sys.stderr, flush=True)
            case ToolResultEndEvent(tool_call_id=call_id, state=state):
                print(f"[工具结果 {call_id}] {state}", file=sys.stderr, flush=True)
            case ReplyEndEvent(finished_reason=reason):
                if has_text:
                    print(flush=True)
                if reason != ReplyFinishedReason.COMPLETED:
                    reason_value = ReplyFinishedReason(reason).value
                    print(f"[回复结束] {reason_value}", file=sys.stderr, flush=True)


def create_agent(api_key: str) -> Agent:
    """两个示例共用同样的 Agent 配置。"""
    return Agent(
        name="Friday",
        system_prompt="You are a helpful assistant named Friday.",
        model=DashScopeChatModel(
            credential=DashScopeCredential(api_key=api_key),
            model="qwen-plus",
        ),
        toolkit=Toolkit(tools=[Bash(), Read(), Write(), Edit()]),
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description="AgentScope 回复示例")
    parser.add_argument(
        "--mode",
        choices=("reply", "stream"),
        default="reply",
        help="reply：等待完整回复（默认）；stream：边接收边输出",
    )
    parser.add_argument("prompt", nargs="?", default="你好，请介绍一下你自己。")
    args = parser.parse_args()

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        parser.exit(1, "请先设置 DASHSCOPE_API_KEY 环境变量。\n")

    agent = create_agent(api_key)
    user_msg = UserMsg(name="user", content=args.prompt)

    if args.mode == "reply":
        await run_reply_example(agent, user_msg)
    else:
        await run_stream_example(agent, user_msg)


if __name__ == "__main__":
    asyncio.run(main())
