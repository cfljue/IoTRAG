"""RAG Agent CLI 入口 — 多 Agent 协同 + 自动会话管理"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chat_engine import MultiAgentChatEngine


def pick_session() -> MultiAgentChatEngine:
    """列出已有会话，选一个或新建。"""
    sessions = MultiAgentChatEngine.list_sessions()
    if sessions:
        print("已有会话:")
        for i, s in enumerate(sessions, 1):
            print(f"  [{i}] {s}")
        print(f"  [n] 新建会话")
        choice = input("选择: ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(sessions):
            sid = sessions[int(choice) - 1]
            engine = MultiAgentChatEngine(session_id=sid)
            msg_count = len(engine._memory.get_all())
            print(f"会话 [{sid}] 已恢复，历史消息: {msg_count} 条\n")
            return engine

    print("开始新会话（名称将根据你的第一个问题自动生成）\n")
    engine = MultiAgentChatEngine(session_id="_new_")
    return engine


def main():
    print("阿里云物联网平台 RAG Agent (多 Agent + DeepSeek)")
    print("Agent: API | Guide | FAQ | Concept + Critic")

    engine = pick_session()
    print("命令: /sessions 查看会话  /new 新建  /switch <名称> 切换  /quit 退出\n")

    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break

        if not q:
            continue

        # ── 斜杠命令 ──
        if q.startswith("/"):
            cmd, _, arg = q[1:].partition(" ")
            cmd = cmd.lower()
            if cmd in ("quit", "exit", "q"):
                break
            elif cmd == "sessions":
                sessions = MultiAgentChatEngine.list_sessions()
                if sessions:
                    print("已有会话:")
                    for i, s in enumerate(sessions, 1):
                        mark = " ← 当前" if s == engine.session_id else ""
                        print(f"  [{i}] {s}{mark}")
                else:
                    print("暂无历史会话")
                continue
            elif cmd == "new":
                engine = MultiAgentChatEngine(session_id="_new_")
                print("开始新会话（名称将根据第一个问题自动生成）\n")
                continue
            elif cmd == "switch":
                if arg:
                    engine = MultiAgentChatEngine(session_id=arg)
                    msg_count = len(engine._memory.get_all())
                    print(f"已切换到 [{arg}]，历史消息: {msg_count} 条\n")
                else:
                    engine = pick_session()
                continue
            elif cmd == "reset":
                engine.reset()
                engine = MultiAgentChatEngine(session_id="_new_")
                print("当前会话已清除\n")
                continue
            else:
                print(f"未知命令: /{cmd}，可用: /sessions /new /switch /reset /quit")
                continue

        print("路由中...")
        result = engine.chat(q)

        # 首次对话后自动重命名会话
        if engine.session_id == "_new_":
            engine.auto_name(q)

        print(f"  [Intent: {result['intent']}] [Query: {result.get('rewritten_query', q)[:60]}]")
        print(f"\n{result['answer']}\n")
        print("── 知识库来源 ──")
        for i, s in enumerate(result.get("sources", [])[:5], 1):
            print(f"  [{i}] {s['title']} | {s['section']}")
            if s.get("source_url"):
                print(f"      {s['source_url']}")
        print()


if __name__ == "__main__":
    main()
