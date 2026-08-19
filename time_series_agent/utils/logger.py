from pathlib import Path
import json
from datetime import datetime
from typing import Any, List, Tuple
import os

# 不再使用固定的 LOG_FILE，改为动态生成
# LOG_FILE = Path("logs/system.log")
# LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# 全局变量存储当前日志文件路径
_current_log_file: Path = None


def _get_log_file() -> Path:
    """获取当前日志文件路径，如果未设置则创建新的"""
    global _current_log_file
    if _current_log_file is None:
        # 创建 logs 目录
        log_dir = Path("logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # 以时间戳命名日志文件
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        _current_log_file = log_dir / f"system_{timestamp}.log"
        
        # 写入启动标记
        with open(_current_log_file, "w", encoding="utf-8") as f:
            f.write(f"{'='*60}\n")
            f.write(f"日志会话开始: {datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}\n")
            f.write(f"{'='*60}\n\n")
    
    return _current_log_file


def set_log_file(file_path: str | Path):
    """
    手动设置日志文件路径（可选）
    
    Args:
        file_path: 日志文件路径
    """
    global _current_log_file
    _current_log_file = Path(file_path)
    _current_log_file.parent.mkdir(parents=True, exist_ok=True)


def logger(*args: Any, sep: str = " ", end: str = "\n"):
    """
    智能日志函数，自动识别不同类型的参数
    每次运行写入不同的日志文件（以时间戳命名）
    
    Args:
        args: 可变参数
        sep: 分隔符
        end: 结尾符
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    parts = []
    
    for arg in args:
        # 1. 消息列表格式
        if _is_message_list(arg):
            parts.append(_format_message_list(arg))
        # 2. 字典
        elif isinstance(arg, dict):
            parts.append(json.dumps(arg, ensure_ascii=False, indent=2))
        # 3. 列表/元组
        elif isinstance(arg, (list, tuple)):
            parts.append(json.dumps(arg, ensure_ascii=False, indent=2))
        # 4. 其他
        else:
            parts.append(str(arg))
    
    content = f"[{timestamp}] {sep.join(parts)}"
    
    # 获取当前日志文件
    log_file = _get_log_file()
    
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(content + end)


def _is_message_list(obj: Any) -> bool:
    """判断是否为消息列表格式"""
    if not isinstance(obj, (list, tuple)) or len(obj) == 0:
        return False
    first = obj[0]
    if not isinstance(first, (list, tuple)) or len(first) != 2:
        return False
    if not isinstance(first[0], str):
        return False
    return True


def _format_message_list(msg_list: List[Tuple[str, str]]) -> str:
    """格式化消息列表为可读文本"""
    lines = []
    lines.append("")
    lines.append("┌" + "─" * 58 + "┐")
    lines.append("│ 消息链 (共 {} 条)".format(len(msg_list)).ljust(59) + "│")
    lines.append("├" + "─" * 58 + "┤")
    
    for idx, (role, content) in enumerate(msg_list):
        role_label = role.upper()
        content_str = str(content)
        
        # 截断过长内容
        if len(content_str) > 300:
            content_str = content_str[:300] + f"... [截断, 共{len(content_str)}字符]"
        
        # 角色标签
        if role_label == "SYSTEM":
            label = "⚙️ SYS"
        elif role_label == "HUMAN":
            label = "👤 USR"
        elif role_label == "ASSISTANT":
            label = "🤖 AI"
        else:
            label = f"📌 {role_label[:4]}"
        
        lines.append(f"│ {label} {content_str[:50]}".ljust(59) + "│")
        
        # 如果内容较长，换行显示
        if len(content_str) > 50:
            for line in _wrap_text(content_str[50:], 50):
                lines.append(f"│    {line}".ljust(59) + "│")
        
        if idx < len(msg_list) - 1:
            lines.append("├" + "─" * 58 + "┤")
    
    lines.append("└" + "─" * 58 + "┘")
    return "\n".join(lines)


def _wrap_text(text: str, width: int = 50) -> List[str]:
    """按宽度分割文本"""
    lines = []
    for i in range(0, len(text), width):
        lines.append(text[i:i+width])
    return lines


# ============================================================
# 使用示例
# ============================================================

if __name__ == "__main__":
    # 1. 消息列表
    messages = [
        ("system", "你是一位时间序列预测专家。你的任务是基于提供的数据进行预测。"),
        ("human", "请分析以下数据..."),
    ]
    logger(messages)
    
    # 2. 普通消息
    logger("普通消息", "数值:", 123)
    
    # 3. 字典
    logger({"key": "value", "data": [1, 2, 3]})
    
    # 4. 混合
    logger("处理完成", {"status": "success"}, "耗时:", 1.23, "秒")
    
    print(f"日志已写入: {_get_log_file()}")