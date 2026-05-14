"""
STW-TA 命令行对话
原创架构对话系统
"""

from stw_ta.original_llm import STWTAConversationSystem

def main():
    system = STWTAConversationSystem()
    system.initialize()
    
    print("\n" + "=" * 50)
    print("STW-TA 原创对话系统")
    print("基于时空权重思维架构")
    print("输入 'exit' 退出")
    print("=" * 50 + "\n")
    
    while True:
        try:
            user_input = input("你: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "退出"]:
                print("\nSTW-TA: 再见！期待下次交流！")
                break
            
            response = system.chat(user_input)
            print(f"\nSTW-TA: {response}\n")
            
        except KeyboardInterrupt:
            print("\n\nSTW-TA: 再见！")
            break

if __name__ == "__main__":
    main()
