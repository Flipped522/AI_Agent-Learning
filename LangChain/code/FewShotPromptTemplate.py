from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate

# ---------- Step 1: 准备示例数据 ----------
# 每个示例是一个字典，key 可以自定义（但要和 example_prompt 里的变量名对应）
examples = [
    {"input": "高兴", "output": "开心"},
    {"input": "难过", "output": "悲伤"},
    {"input": "生气", "output": "愤怒"},
    {"input": "美丽", "output": "漂亮"},
]

# ---------- Step 2: 定义"单条示例的格式" ----------
# 控制每条示例以什么格式展现在 Prompt 中
example_formatter = PromptTemplate(
    template="输入: {input}\n输出: {output}",
    input_variables=["input", "output"]
)

# ---------- Step 3: 创建少样本模板 ----------
few_shot_prompt = FewShotPromptTemplate(
    examples=examples,                          # 示例列表
    example_prompt=example_formatter,            # 单条示例怎么格式化
    prefix="以下是一些同义词转换的例子：",        # 示例前面的引导文字
    suffix="\n输入: {input}\n输出:",             # 示例后面的实际问题模板
    input_variables=["input"]                    # suffix 中出现的变量
)

# ---------- Step 4: 生成完整 Prompt 并查看 ----------
full_prompt = few_shot_prompt.invoke({"input": "兴奋"})
print(full_prompt.to_string())