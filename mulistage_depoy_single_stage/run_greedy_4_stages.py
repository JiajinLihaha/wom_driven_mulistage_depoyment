import config

# 修改配置以运行 6 阶段的纯贪心基准测试
config.ADP_ENABLED = False

# 运行 main
if __name__ == "__main__":
    from main import main
    print("============================================================")
    print(" 开始运行纯贪心测试 (无 ADP), 阶段数: 4 ")
    print("============================================================")
    main()
