import asyncio
import os
import sys
from pathlib import Path

from agentscope.agent import Agent
from agentscope.credential import DashScopeCredential
from agentscope.event import TextBlockDeltaEvent, ToolCallStartEvent, ToolResultEndEvent
from agentscope.message import UserMsg
from agentscope.model import DashScopeChatModel
from agentscope.permission import PermissionBehavior, PermissionContext, PermissionRule
from agentscope.state import AgentState
from agentscope.tool import Toolkit, Write


async def main() -> None:
	api_key = os.getenv("DASHSCOPE_API_KEY")
	if not api_key:
		raise RuntimeError("请先设置 DASHSCOPE_API_KEY 环境变量。")

	target = Path(__file__).resolve().parents[1] / "bubble_sort.py"
	write_tool = Write()
	# 只授权写入这一个文件，不为示例开启 Bash 或全局写权限。
	permission_context = PermissionContext(
		allow_rules={
			write_tool.name: [
				PermissionRule(
					tool_name=write_tool.name,
					rule_content=str(target),
					behavior=PermissionBehavior.ALLOW,
					source="stream_case",
				),
			],
		},
	)
	agent = Agent(
		name="Friday",
		system_prompt=(
			"你是 Friday，使用中文回答。"
			f"用户要求在根目录创建 Python 文件时，使用 Write 工具写入 {target}。"
			"如果用户追问上一轮的任务，只回答问题，不再次调用工具。"
		),
		model=DashScopeChatModel(
			credential=DashScopeCredential(api_key=api_key),
			model="qwen-plus",
		),
		toolkit=Toolkit(tools=[write_tool]),
		state=AgentState(permission_context=permission_context),
	)

	# 两轮复用同一个 Agent；每次只传当前轮的用户消息。
	for prompt in (
		"请在根目录创建一个 py 文件，写一个冒泡排序的算法函数",
		"我上一轮说的任务是什么？",
	):
		print(f"我: {prompt}", flush=True)
		async for event in agent.reply_stream(UserMsg(name="user", content=prompt)):
			match event:
				case TextBlockDeltaEvent(delta=delta):
					print(delta, end="", flush=True)
				case ToolCallStartEvent(tool_call_name=name):
					print(f"[工具调用] {name}", file=sys.stderr, flush=True)
				case ToolResultEndEvent(state=state):
					print(f"[工具结果] {state}", file=sys.stderr, flush=True)
		print("\n", flush=True)


if __name__ == "__main__":
	asyncio.run(main())
