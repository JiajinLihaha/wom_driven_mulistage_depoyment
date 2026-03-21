import pandas as pd
import numpy as np

# 读取结果文件
df = pd.read_excel('full_model_results.xlsx')
print("="*60)
print("运行结果汇总")
print("="*60)
print(df.to_string())
print("\n" + "="*60)
print("问题分析")
print("="*60)

# 检查问题
if df['利润'].sum() == 0:
    print("⚠️ 警告：所有阶段的利润都为0")
    
if df['车队规模'].sum() == 0:
    print("⚠️ 警告：所有阶段的车队规模都为0")
    
if df['总需求'].sum() == 0:
    print("⚠️ 警告：所有阶段的总需求都为0")
    print("   这可能是导致利润为0的根本原因")
else:
    print(f"✓ 总需求不为0: {df['总需求'].sum():.2f}")
    
if df['总服务量'].sum() == 0:
    print("⚠️ 警告：所有阶段的总服务量都为0")
else:
    print(f"✓ 总服务量不为0: {df['总服务量'].sum():.2f}")

print("\n详细数据:")
for idx, row in df.iterrows():
    print(f"\n阶段 {row['阶段']}:")
    print(f"  利润: {row['利润']:.2f}")
    print(f"  车队规模: {row['车队规模']:.0f}")
    print(f"  平均价格: {row['平均价格']:.2f}")
    print(f"  总需求: {row['总需求']:.0f}")
    print(f"  总服务量: {row['总服务量']:.2f}")
