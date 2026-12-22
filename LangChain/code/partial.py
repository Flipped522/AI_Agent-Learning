from langchain_core.prompts import PromptTemplate
# ============================================================
# 场景：一个基础模板，在不同场景下预先填好部分变量
# ============================================================
base_prompt = PromptTemplate.from_template(
    "你是{role}，请向{audience}解释：{concept}"
)

# ----- 方式一：.partial() 方法（更灵活，运行时动态决定固定值）-----
# 提前填好 role 和 audience，返回的新模板只剩 1 个变量 concept
explainer = base_prompt.partial(role="Python编程导师", audience="初学者")
print(explainer.invoke({"concept": "递归函数"}))
# 输出：text='你是Python编程导师，请向初学者解释：递归函数'

# 还可以"分步 partial"——逐步缩小变量的范围
step1 = base_prompt.partial(role="Python编程导师")
step2 = step1.partial(audience="机器学习工程师")
print(step2.invoke({"concept": "梯度下降"}))
# 输出：text='你是Python编程导师，请向机器学习工程师解释：梯度下降'

# ----- 方式二：partial_variables 构造函数参数（定义时直接写死）-----
prompt_with_default = PromptTemplate(
    template="请解释{concept}，使用{style}风格，语言为{lang}",
    input_variables=["concept"],                        # 告诉调用者：你只需要传 concept
    partial_variables={"style": "简单易懂", "lang": "中文"}  # style 和 lang 已经锁死
)
print(prompt_with_default.invoke({"concept": "闭包"}))
# 输出：text='请解释闭包，使用简单易懂风格，语言为中文'