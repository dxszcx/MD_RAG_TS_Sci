"""
消息打印工具函数
"""

import json
from typing import List, Union, Dict, Any
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage


def print_messages(messages: Union[List[Dict], List[Any], Any], title: str):
    print("\n" + "=" * 80)
    print(f" {title} ")
    print("=" * 80)

    if not isinstance(messages, list):
        messages = [messages]

    if not messages:
        print("⚠️ 没有消息")
        print("=" * 80)
        return

    for i, msg in enumerate(messages, 1):
        print(f"\n📨 消息 {i}/{len(messages)}")
        print("-" * 60)

        # ★★★ 如果是元组，先转换为 LangChain 消息 ★★★
        if isinstance(msg, tuple) and len(msg) == 2:
            role, content = msg[0], msg[1]
            if role == "system":
                msg = SystemMessage(content=content)
            elif role == "human" or role == "user":
                msg = HumanMessage(content=content)
            elif role == "assistant" or role == "ai":
                msg = AIMessage(content=content)
            elif role == "tool":
                msg = ToolMessage(content=content, tool_call_id="unknown")
            else:
                msg = HumanMessage(content=f"[{role}] {content}")

        if hasattr(msg, 'type') or hasattr(msg, '__class__'):
            _print_langchain_message(msg)
        elif isinstance(msg, dict):
            _print_dict_message(msg)
        elif isinstance(msg, str):
            _print_text_message(msg)
        else:
            _print_other_message(msg)

        print("-" * 60)

    print("\n" + "=" * 80)
    print(f"✅ 共 {len(messages)} 条消息")
    print("=" * 80)


def _print_langchain_message(msg: Any):
    """打印 LangChain 消息"""
    # 获取消息类型
    msg_type = type(msg).__name__

    # 图标映射
    emoji_map = {
        'HumanMessage': '👤',
        'AIMessage': '🤖',
        'SystemMessage': '⚙️',
        'ToolMessage': '🔧'
    }
    emoji = emoji_map.get(msg_type, '📨')

    print(f"{emoji} 类型: {msg_type}")

    # 打印内容
    if hasattr(msg, 'content'):
        content = msg.content
        print(f"内容:")
        _print_content(content)

    # 打印其他属性
    if hasattr(msg, 'name') and msg.name:
        print(f"名称: {msg.name}")

    if hasattr(msg, 'tool_call_id') and msg.tool_call_id:
        print(f"工具调用ID: {msg.tool_call_id}")

    if hasattr(msg, 'tool_calls') and msg.tool_calls:
        print(f"工具调用:")
        for tool in msg.tool_calls:
            print(f"  🔧 {tool.get('name')}")
            print(f"    参数: {tool.get('args')}")

    if hasattr(msg, 'response_metadata') and msg.response_metadata:
        print(f"响应元数据:")
        for key, value in msg.response_metadata.items():
            print(f"  {key}: {value}")

    if hasattr(msg, 'usage_metadata') and msg.usage_metadata:
        print(f"使用统计:")
        for key, value in msg.usage_metadata.items():
            print(f"  {key}: {value}")




def _print_dict_message(msg: dict[str, Any]):
    """打印字典格式消息"""
    print(f"类型: {msg.get('type', 'unknown')}")

    # 打印角色
    role = msg.get('role') or msg.get('type')
    if role:
        role_map = {
            'user': '👤',
            'assistant': '🤖',
            'system': '⚙️',
            'tool': '🔧'
        }
        emoji = role_map.get(role, '📨')
        print(f"{emoji} 角色: {role}")

    # 打印内容
    if 'content' in msg:
        print("内容:")
        _print_content(msg['content'])

    # 打印工具调用
    if 'tool_calls' in msg:
        print("工具调用:")
        for tool in msg['tool_calls']:
            print(f"  🔧 {tool.get('function', {}).get('name')}")
            print(f"    参数: {tool.get('function', {}).get('arguments')}")

    # 打印其他字段
    for key, value in msg.items():
        if key not in ['type', 'role', 'content', 'tool_calls']:
            print(f"{key}: {value}")


def _print_text_message(msg: str):
    """打印文本消息"""
    print("类型: TextMessage")
    print("内容:")
    _print_content(msg)


def _print_other_message(msg: Any):
    """打印其他格式的消息"""
    print(f"类型: {type(msg).__name__}")
    try:
        print(f"内容: {str(msg)[:500]}...")
    except:
        print("内容: (无法显示)")


def _print_content(content: Any, indent: str):
    """智能打印内容"""
    if not content:
        print(f"{indent}(空内容)")
        return

    # 如果是多模态内容（列表）
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                if item.get('type') == 'text':
                    text = item.get('text', '')
                    _print_formatted_text(text, indent + "  ")
                elif item.get('type') == 'image_url':
                    url = item.get('image_url', {}).get('url', '')
                    if url.startswith('data:image'):
                        print(f"{indent}  🖼️ 图片 (base64, 已隐藏)")
                    else:
                        print(f"{indent}  🖼️ 图片: {url[:100]}...")
                else:
                    print(f"{indent}  📎 {json.dumps(item, ensure_ascii=False, indent=2)}")
        return

    # 如果是字符串
    if isinstance(content, str):
        _print_formatted_text(content, indent)
        return

    # 如果是其他类型
    try:
        print(f"{indent}{json.dumps(content, ensure_ascii=False, indent=2)}")
    except:
        print(f"{indent}{str(content)[:500]}...")


def _print_formatted_text(text: str, indent: str):
    """格式化打印文本内容"""
    if not text:
        print(f"{indent}(空内容)")
        return

    # 检查是否是 Markdown 格式
    if '# ' in text or '## ' in text or '### ' in text:
        lines = text.split('\n')
        for line in lines:
            line = line.rstrip()
            if not line:
                print()
                continue

            # 处理标题
            if line.startswith('# '):
                print(f"\n{indent}📌 {line[2:]}")
                print(f"{indent}{'=' * (len(line[2:]) + 4)}")
            elif line.startswith('## '):
                print(f"\n{indent}  📍 {line[3:]}")
                print(f"{indent}{'-' * (len(line[3:]) + 4)}")
            elif line.startswith('### '):
                print(f"\n{indent}    🔹 {line[4:]}")
            elif line.startswith('#### '):
                print(f"\n{indent}      🔸 {line[5:]}")
            # 处理列表
            elif line.startswith('- ') or line.startswith('* '):
                print(f"{indent}  • {line[2:]}")
            elif line.strip().startswith('1.') or line.strip().startswith('2.') or line.strip().startswith('3.'):
                print(f"{indent}  {line.strip()}")
            # 处理普通文本
            else:
                # 检查是否包含 Markdown 粗体或斜体
                if '**' in line or '*' in line or '`' in line:
                    # 简单清理 Markdown 标记，保留可读性
                    line = line.replace('**', '').replace('*', '').replace('`', '')
                print(f"{indent}{line}")
    else:
        # 普通文本，按段落分割
        paragraphs = text.split('\n\n')
        for i, para in enumerate(paragraphs):
            if para.strip():
                if i > 0:
                    print()
                print(f"{indent}{para.strip()}")


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    # 示例1：LangChain 消息
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

    messages_langchain = [
        SystemMessage(content="你是专业的AI助手"),
        HumanMessage(content="请分析时间序列数据"),
        AIMessage(content="""
# 分析报告

## 1. 数据概览
- 数据长度: 608
- 均值: 32.37°C

## 2. 趋势分析
- 趋势方向: 上升
- 趋势强度: 0.65
""")
    ]

    print_messages(messages_langchain, "📊 LangChain 消息示例")

    # 示例2：字典消息
    messages_dict = [
        {
            "role": "system",
            "content": "你是专业的AI助手"
        },
        {
            "role": "user",
            "content": "请分析时间序列数据"
        },
        {
            "role": "assistant",
            "content": "# 分析结果\n\n## 摘要\n数据呈现上升趋势"
        }
    ]

    print_messages(messages_dict, "📊 字典消息示例")

    # 示例3：包含工具调用的消息
    messages_with_tools = [
        {
            "type": "ai",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "basic_stats_tool",
                        "arguments": "{}"
                    }
                }
            ]
        },
        {
            "type": "tool",
            "content": '{"mean": 32.37, "std": 5.45}',
            "tool_call_id": "call_123"
        }
    ]

    print_messages(messages_with_tools, "🔧 工具调用消息示例")

    # 示例4：单个消息
    single_message = AIMessage(content="这是一条单独的消息")
    print_messages(single_message, "📨 单条消息示例")