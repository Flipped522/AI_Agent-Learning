# LangChain

[TOC]

## 1. 框架的必要性

LangChain 是用于开发大语言模型应用的开源框架。它把访问模型、组织提示词、处理结果和连接步骤等工作抽象为可复用组件。 

如果每次重新编写请求和解析逻辑，重复代码会越来越多。LangChain 提供模型、消息、提示词模板、输出解析器和流程组合接口，帮助我们组织这些步骤。

框架负责组织调用，模型负责生成内容。业务规则、事实检查与异常处理仍然由程序和使用者承担。

## 2. 示例

### 2.1 安装测试

```python
import os
from pathlib import Path
from dotenv import load_dotenv

env_path = Path.cwd() / ".env"
if not env_path.is_file():
    raise FileNotFoundError(f"当前目录没有 .env：{env_path}")
load_dotenv(env_path, override=False)

api_key = os.getenv("OPENAI_API_KEY")
model_name = os.getenv("OPENAI_MODEL")
print("密钥已配置：", bool(api_key))
print("模型标识：", model_name)
if not api_key or not model_name:
    raise ValueError("请先填写 API Key 和模型标识")
```

### 2.2 直接使用厂商SDK

```python
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

# 以脚本所在目录为准定位 .env，避免从别的目录启动时找不到
load_dotenv(Path(__file__).resolve().parent / ".env")
client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
result = client.chat.completions.create(
    model=os.environ["OPENAI_MODEL"],
    messages=[{
        "role": "user",
        "content": "面向 Python 初学者解释字典：先给一句定义，再给一个小例子。",
    }],
)
print(result.choices[0].message.content)
```

### 2.3 使用LangChain调用

```python
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 以脚本所在目录为准定位 .env，避免从别的目录启动时找不到
load_dotenv(Path(__file__).resolve().parent / ".env")
model = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    timeout=60,
    max_retries=2,
)
reply = model.invoke(
    "面向 Python 初学者解释字典：先给一句定义，再给一个小例子。"
)
print("返回类型：", type(reply).__name__)
print("文字内容：", reply.text)
```

### 2.4 init初始化

```python
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv(".env")
model = init_chat_model(
    model=os.environ["OPENAI_MODEL"],
    model_provider="openai",
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    timeout=60,
    max_retries=2,
)
print(model.invoke("给刚学完 Python 列表的学习者安排一道字典入门练习。").text)
```

## 3. 提示词模版

### 3.1 定义

提示词模版（Prompt Template）能将Prompt中的固定部分与可变部分分开，通过传入不同变量值，可以生成不同的完整Prompt。

常见的提示词模板架构如下：

```mermaid
graph TD
    Base["BasePromptTemplate（基类）"]
    Base --> Str["StringPromptTemplate"]
    Base --> ChatBase["BaseChatPromptTemplate"]
    Base --> MsgBase["BaseMessagePromptTemplate"]

    Str --> PT["PromptTemplate"]
    PT --> FS["FewShotPromptTemplate"]
    ChatBase --> CPT["ChatPromptTemplate"]
    MsgBase --> MP["MessagesPlaceholder"]
```
其中常见的为`PromptTemplate`、`ChatPromptTemplate`、`MessagePlaceholder`和`FewShotPromptTemplate`。

- PromptTemplate：输入为变量字典，输出为一个纯文本字符串，不涉及对话的场景。
- ChatPromptTemplate：输入为变量字典 ，输出为一个消息列表（含角色）。
- MessagesPlaceholder：输入为变量字典和消息列表，输出为嵌入了历史对话的消息列表，适合在多轮对话中插入前面的聊天记录。
- FewShotPromptTemplate：输入为变量字典和示例集，输出为前面拼接了示例的完整Prompt，适合让模型 按照示例格式回答问题。

提示词模板具体的工作方式如下：

```mermaid
graph TD
    A["变量值字典（如 {'topic': 'AI'}）"] --> B["模板引擎格式化（把 {topic} 替换成 'AI'）"]
    B --> C["生成 PromptValue 对象（一种统一中间格式）"]
    C --> D["交给聊天模型 / LLM"]
```
其中`PromptValue`为模版输出的统一包装，如果后面接的是聊天模型，它会自动转换成消息列表，如果接的是传统的LLM，它就会转换成字符串。

### 3.2 PromptTemplate

PromptTemplate只将变量替换成对应的值，并生成一个字符串。

```python
from langchain_core.prompts import PromptTemplate

# ============================================================
# 方式一：from_template() 类方法 —— 最推荐，自动识别变量
# ============================================================
# 你只需写模板字符串，LangChain 会自动识别花括号 {} 里的变量名
prompt = PromptTemplate.from_template(
    "请用{style}风格，写一篇关于{topic}的短文，字数不超过{words}字。"
)

# .invoke() 方法接收一个字典：key 是变量名，value 是你要填的值
result = prompt.invoke({"style": "幽默", "topic": "程序员的一天", "words": "100"})
print(result)
# 输出结果：text='请用幽默风格，写一篇关于程序员的一天的短文，字数不超过100字。'
# 注意：result 的类型是 PromptValue，不是一个普通 str
# 它内部包含了一个 .text 属性可以取到字符串

# ============================================================
# 方式二：构造函数 + 显式声明 input_variables
# ============================================================
# 如果你想让代码更"自描述"（其他开发者一眼就知道有哪些变量），用这种方式
prompt2 = PromptTemplate(
    template="将以下文本翻译成{target_lang}：\n{text}",
    input_variables=["target_lang", "text"]  # 显式告诉别人模板有哪些变量
)
result2 = prompt2.invoke({"target_lang": "英文", "text": "今天天气真好"})
print(result2)
# 输出结果：text='将以下文本翻译成英文：\n今天天气真好'
```

若当某一个模板中某些变量的值**总是固定的**或**可以先确定的**，可以用 `partial` 机制先填好这些变量，返回一个"变量更少"的新模板。 partial可以让你提前填好那些固定的值，返回一个变量更少的新模板。相当于给模板设了默认参数。如下所示：

```python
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
```

### 3.3 ChatPromptTemplate

ChatPromptTemplate 是专门为对话场景设计的模板。它可以生成一个消息列表，每条消息都带有"是谁说的"的角色标签。 

三种角色如下：

| 角色标识   | 生成的 Message 对象类型 | 含义                                    | 举例                               |
| :--------- | :---------------------- | :-------------------------------------- | :--------------------------------- |
| `"system"` | `SystemMessage`         | 系统级指令，设定 AI 的"人设"和行为边界  | "你是一个有10年经验的Python工程师" |
| `"human"`  | `HumanMessage`          | 用户说的话，代表使用者的输入            | "请解释什么是装饰器"               |
| `"ai"`     | `AIMessage`             | AI 之前的回复，用于多轮对话中提供上下文 | "装饰器是一种..."                  |

使用示例如下：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# ============================================================
# 用元组形式构建聊天模板（最推荐）
# 每个元组 = (角色标识字符串, 内容模板字符串)
# ============================================================
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个{role}，回答风格{style}。"),   # 第一条：系统设定
    ("human", "请回答关于{topic}的问题"),               # 第二条：用户第一句话
    ("human", "{question}")                             # 第三条：用户具体问题
])

# 调用：和 PromptTemplate 一样，传变量字典
messages = chat_prompt.invoke({
    "role": "资深Python工程师",
    "style": "简洁直接",
    "topic": "Python异步编程",
    "question": "asyncio 和 threading 有什么区别？"
})

# 遍历输出，看看生成了什么
for msg in messages.messages:
    print(f"[{type(msg).__name__}] {msg.content}")

chat_prompt2 = ChatPromptTemplate.from_messages([
    SystemMessage(content="你是一个有用的AI助手。"),          # 纯固定 → Message 对象
    HumanMessage(content="你好！"),                            # 纯固定 → Message 对象
    AIMessage(content="你好！有什么可以帮你的？"),              # 纯固定 → Message 对象
    ("human", "请用{lang}介绍一下{framework}。")              # 含变量 → 元组
])

messages2 = chat_prompt2.invoke({"lang": "中文", "framework": "LangChain"})
for msg in messages2.messages:
    print(f"[{type(msg).__name__}] {msg.content}")
```

**如果使用聊天模型（ChatOpenAI、ChatAnthropic），必须使用ChatPromptTemplate，因为这些模型的API接收的是消息数组而不是纯文本。**

### 3.4 MessagesPlaceholder

MessagesPlaceholder 是 ChatPromptTemplate 的一个特殊工具，它在模板中预留一个"插槽"，在运行时接收一个消息列表，并把它原样插入到那个位置。这个提示词模板主要是为了解决模型无法记住历史对话的问题。

使用示例如下：

```python
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# ============================================================
# 定义模板：系统消息 + 历史记录插槽 + 当前用户输入
# ============================================================
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个对话助手。"),
    MessagesPlaceholder(variable_name="history"),   # ← 插槽！运行时会被替换成真实的历史消息
    ("human", "{input}")
])

# ============================================================
# 调用：传一个消息列表给 history
# ============================================================
messages = prompt.invoke({
    "history": [
        HumanMessage(content="什么是Python？"),
        AIMessage(content="Python是一种解释型、通用的高级编程语言。"),
        HumanMessage(content="它适合做什么？"),
        AIMessage(content="Python适合Web开发、数据分析、AI/ML等领域。"),
    ],
    "input": "那我想学AI，应该从哪里开始？"
})

for msg in messages.messages:
    prefix = "[SYS]" if type(msg).__name__ == "SystemMessage" else \
             "[HUM]" if type(msg).__name__ == "HumanMessage" else \
             "[AI ]" if type(msg).__name__ == "AIMessage" else "  "
    print(f"{prefix} [{type(msg).__name__}] {msg.content}")
```

需要注意的是：**history必须是消息对象Message的列表，如果当前没有历史记录，可以传空列表[]，不能传None或者不传**。

除此之外，也有如下的写法：

```python
# 简写形式：("placeholder", "{变量名}") 等同于 MessagesPlaceholder(variable_name="变量名")
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是AI助手"),
    ("placeholder", "{history}"),    # ← 等同于 MessagesPlaceholder(variable_name="history")
    ("human", "{input}")
])
```

### 3.5 FewShotPromptTemplate(少样本模板) 

FewShotPromptTemplate 是一种"带示例"的模板。它不仅包含 Prompt 指令，还会自动把事先准备好的示例（输入→输出的范例）拼接到 Prompt 里，它主要是将多个东西拼成一条完整的Prompt，主要包含prefix、examples和suffix。

```text
[prefix]    ← 引导语："以下是一些同义词转换的例子："
[示例1]     ← 输入: 高兴\n输出: 开心
[示例2]     ← 输入: 难过\n输出: 悲伤
[示例3]     ← 输入: 生气\n输出: 愤怒
[suffix]    ← 实际问题：\n输入: 兴奋\n      输出:
```
使用的示例如下：

```python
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
```

### 3.6 面试题

1.PromptTemplate 和 ChatPromptTemplate 的区别是什么？ 

`answer`（ ==要说到具体的场景==）: 

​	**PromptTemplate** 生成的是一个**纯文本字符串**，一般用于单轮的文本生成、翻译、摘要、分类这类不需要区分对话角色的场景。**ChatPromptTemplate** 生成的是一个**带角色的消息列表**，每条消息都会标明角色，比如 `system`（系统指令）、`human`（用户输入）或 `ai`（模型回复）。在实际开发里，如果我们调用的是现代的**聊天模型**（比如 `ChatOpenAI`、`ChatAnthropic`），**必须使用 ChatPromptTemplate**，因为这些模型的底层 API 接收的是消息数组，而不是一段纯文本。

2.partial() 和 partial_variables 有什么区别？ 

`answer`（ ==要说到具体的场景==）: 

​	**partial_variables** 是在**定义模板时**通过构造函数直接传入固定值，适合用来绑定**团队约定的常量**（比如全局统一用中文回答），别人一看模板定义就知道默认值是什么。**partial()** 是在模板创建好之后，在**运行时**调用方法传入部分变量，并返回一个变量更少的新模板。它适合值在运行时才能确定的场景（比如从**配置文件或环境变量**里读取），也方便基于同一个基础模板派生出多个不同版本。

3.MessagesPlaceholder 的 variable_name 参数有什么作用？ 

`answer`（ ==要说到具体的场景==）: 
	**variable_name** 的核心作用是**做”键名映射“——指定在调用 .invoke() 时，输入字典里哪个 key 对应的值会被插入到这个对话历史插槽里**。比如我在模板里写了 MessagesPlaceholder(variable_name="history")，调用时就必须传入 {"history": [...]}。这里还有一个必须注意的细节：**传入的值必须是一个消息列表（Message 对象组成的 list）**。如果当前还没有历史对话，也要传一个**空列表 []**，不能传 None，也不能漏传。

## 4. 输出解释器

### 4.1 为什么需要

​	在实际开发过程中，需要计算机读懂一段文字，因此需要将相关自然语言转换成结构化数据，输出解释器就负责把大模型吐出来的自然语言文本，转换成 Python 中可以直接使用的结构化数据（字典、对象、列表等）。

### 4.2 JsonOutputPraser

JsonOutputPraser通过Pydantic 结构定义目标格式 → 自动生成"格式说明文字" → 把这段文字注入 System Prompt → 引导模型按格式输出 JSON → 解析 JSON 字符串为 Python 字典。工作流程如下：

```mermaid
graph TD
    A["定义 Pydantic 类（描述你想要什么字段）"] --> B["创建 JsonOutputParser（传入你的 Pydantic 类）"]
    B --> C["parser.get_format_instructions() → 生成格式说明文字"]
    C --> D["把格式说明放进 System Prompt → 发给 LLM → LLM 按要求输出 JSON 文本"]
    D --> E["parser.invoke(LLM的返回) → 把 JSON 文本解析成 Python dict"]
```

使用示例如下:

```python
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

# ---------- Step 1: 用 Pydantic 定义你想要的输出结构 ----------
class PrimeInfo(BaseModel):
    prime: list[int] = Field(description="素数列表")
    count: list[int] = Field(description="每个素数对应的「小于它的素数个数」")

# ---------- Step 2: 创建解析器 ----------
json_parser = JsonOutputParser(pydantic_object=PrimeInfo)

# ---------- Step 3: 获取格式说明文字（这是自动生成的！）----------
format_instructions = json_parser.get_format_instructions()
print("======= 模型看到的格式说明 =======")
print(format_instructions)
# 这段文字大概是："输出一个JSON，格式为 {"prime": [...], "count": [...]}"
print("==================================\n")

# ---------- Step 4: 把格式说明放进 System Prompt 发给 LLM ----------
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,                              # temperature=0 使输出更确定
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
)

response = llm.invoke([
    ("system", format_instructions),              # ← 格式说明就是 System Prompt！
    ("human", "任意生成5个 1000~100000 之间的素数，并标出每个素数前面有多少个素数。")
])

print("======= 模型原始输出（一段 JSON 文本）=======")
print(response.content)
print()

# ---------- Step 5: 解析 JSON 文本 → Python dict ----------
parsed = json_parser.invoke(response)
print(f"解析后的 Python 类型: {type(parsed)}")  # <class 'dict'>
print(f"解析后的数据: {parsed}")
# 现在 parsed 是一个字典，用 parsed["prime"][0] 就能取到第一个素数
```

同时，也可以设置 partial 参数：

- partial=True（宽松模式）：用于流式输出场景。模型一边生成，你一边解析还没写完的 JSON。如果某段不完整，返回 None，不报错。
- partial=False（默认/严格模式）：用于最终结果场景。要求 JSON 必须完整合法，否则抛出 OutputParserException。

 JsonOutputParser 也存在局限性：它依赖模型"听懂"格式说明。如果模型太小或 prompt 写得太弱，可能输出不合法的 JSON（缺括号、多了文字等），导致解析失败。

### 4.3 with_structured_output

​	with_structured_output() 是 LangChain 提供的一个方法。它不是通过 Prompt 去"请求"模型输出 JSON，而是直接告诉 API"请把结果按这个结构返回给我"。它和JsonOutputParser的区别如下表所示：

| 对比维度     | JsonOutputParser                       | with_structured_output                     |
| :----------- | :------------------------------------- | :----------------------------------------- |
| **实现原理** | 写 Prompt → 模型"听劝"输出 JSON → 解析 | 调 API 参数 → 厂商引擎强制约束 → 直接返回  |
| **格式保证** | 依赖模型听话程度                       | API 层面 100% 保证                         |
| **返回类型** | Python `dict`（普通字典）              | Pydantic 对象（带类型、可访问）            |
| **适用模型** | 任何模型                               | 需厂商支持（OpenAI、Anthropic、Google 等） |

使用示例入下：

```python
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

# ---------- Step 1: 用 Pydantic 定义你想要的输出结构 ----------
# 这里的 Field 里的 description 是给 LLM 看的"字段含义说明"
class MovieReview(BaseModel):
    title: str = Field(description="电影标题")
    director: str = Field(description="导演姓名")
    year: int = Field(description="上映年份")
    rating: float = Field(description="评分，0.0~10.0之间的浮点数")
    genres: list[str] = Field(description="类型标签列表，如 ['科幻', '冒险']")
    one_sentence_summary: str = Field(description="一句话剧情概括，不超过50字")

# ---------- Step 2: 创建 LLM 并绑定结构化输出 ----------
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
)

# 关键一步：with_structured_output 返回一个新的"能结构化输出的 LLM"
# DeepSeek 等兼容接口需要用函数调用模式；OpenAI 官方接口也支持这种写法
structured_llm = llm.with_structured_output(schema=MovieReview, method="function_calling")

# ---------- Step 3: 调用——直接拿到 Pydantic 对象！----------
# 传自然语言就行，不需要写任何"请输出JSON"的 Prompt！
result = structured_llm.invoke("请评价电影《星际穿越》(Interstellar)")

# 返回的是 MovieReview 对象，直接 .字段名 访问
print(f"返回类型: {type(result)}")               # <class 'MovieReview'>
print(f"片名: {result.title}")                   # 星际穿越
print(f"导演: {result.director}")                # 克里斯托弗·诺兰
print(f"年份: {result.year}")                    # 2014
print(f"评分: {result.rating}/10")               # 9.0
print(f"标签: {', '.join(result.genres)}")       # 科幻, 冒险, 剧情
print(f"简介: {result.one_sentence_summary}")
```

使用 DeepSeek 的 OpenAI 兼容接口，它的原生结构化输出（json_schema）暂不可用，调用时要显式指定 method="function_calling"；OpenAI 官方接口可以省略该参数。

它最重要的优势就是出现厂商切换时，后面的 with_structured_output 调用方式一行都不用改。

### 4.4 PydanticOutputParser

#### 4.4.1 Pydantic

Pydantic 是 Python 中最流行的数据验证库。它让你用 Python 的类型注解（如 name: str、age: int）来定义一个"数据模具"（Model），然后用这个模具来确保数据格式正确。

为什么 LangChain 要依赖 Pydantic？ 因为要告诉大模型"请按这个格式输出"，而"这个格式"需要用一种结构化的方式描述。Pydantic 是 Python 生态里描述数据结构最自然的方式，而且它生成的 JSON Schema 能被 API 直接使用。

Pydantic的特点如下：

>- **类型校验**：传入的类型必须和声明的类型匹配（如 `name: str` → 传 `123` 会报错）
>- **自动转换**：能合理转换的类型自动处理（如 `age: int` → 传 `"30"` 自动转 `int`）
>- **约束条件**：`Field()` 里可以加范围、正则等约束（如 `Field(ge=1, le=10)` 限制 1~10）
>- **自定义校验**：`@field_validator` 写任意校验逻辑（如检查邮箱是否有 `@`）
>- **JSON Schema**：自动生成 JSON Schema 供 API 使用（如 `User.model_json_schema()`）

以下是一个Pydantic的使用示例：

```python
from pydantic import BaseModel, Field, field_validator

# 定义一个"数据模具"——继承 BaseModel
class User(BaseModel):
    name: str                                  # name 必须是字符串
    age: int = Field(ge=0, le=150)             # age 必须是整数，ge=大于等于, le=小于等于
    email: str                                 # email 必须是字符串

    # 自定义校验器：对 email 字段做额外检查
    @field_validator("email")
    @classmethod
    def email_must_contain_at(cls, v):
        """检查 email 里必须包含 @ 符号"""
        if "@" not in v:
            raise ValueError("邮箱格式不正确：缺少 @ 符号")
        return v  # 校验通过后必须返回原值（或处理后的值）

# ========== 测试：正常创建 ==========
user = User(name="张三", age=25, email="zhangsan@example.com")
print(f"用户: {user.name}, 年龄: {user.age}, 邮箱: {user.email}")

# ========== 测试：自动类型转换 ==========
user2 = User(name="李四", age="30", email="lisi@test.com")
# age 传了字符串 "30"，Pydantic 自动转成了整数 30
print(f"自动转换后的 age 类型: {type(user2.age)}")  # <class 'int'>

# ========== 测试：校验不通过 ==========
# 下面两行分别取消注释会报错：
# User(name="王五", age=-1, email="test.com")    # ValidationError: age < 0
# User(name="赵六", age=25, email="no-at-sign")   # ValidationError: 邮箱格式不正确
```

#### 4.4.2 PydanticOutputRarser

PydanticOutputParser 是 JsonOutputParser 的升级版。它同样通过 Prompt 引导模型输出 JSON 文本，但解析时不只是转成字典，而是执行完整的 Pydantic 校验过程——类型转换 + 约束检查 + 自定义校验器——返回一个真正的 Pydantic 对象。它与JsonOutputParser最大的区别是：JsonOutputParser返回的是dict；PydanticOutputParser返回的是BaseModel 实例（带 @field_validator 校验）。

PydanticOutputRarser使用示例如下：

```python
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator

# ---------- Step 1: 定义带校验规则的输出结构 ----------
class MovieReview(BaseModel):
    """电影评论——这个 docstring 也会被放进格式说明里"""
    title: str = Field(description="电影标题")
    rating: int = Field(description="评分，1~10之间的整数", ge=1, le=10)
    summary: str = Field(description="一句话剧情概括")
    recommended: bool = Field(description="是否推荐观看")

    @field_validator("rating")
    @classmethod
    def rating_must_be_reasonable(cls, v):
        """自定义规则：评分必须在 1~10 范围内"""
        if not 1 <= v <= 10:
            raise ValueError("评分必须在 1~10 之间")
        return v

# ---------- Step 2: 创建解析器并构建 Prompt ----------
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.0,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
)

parser = PydanticOutputParser(pydantic_object=MovieReview)

# 注意：parser.get_format_instructions() 会自动生成格式说明
# 把它放进 System Prompt 里，告诉模型"请按这个格式输出"
messages = [
    SystemMessage(content=parser.get_format_instructions()),
    HumanMessage(content="请评价电影《肖申克的救赎》")
]

# ---------- Step 3: 调用 LLM 并解析 ----------
response = llm.invoke(messages)      # 先获取模型回复
result = parser.invoke(response)     # 再解析 + Pydantic 校验

print(f"返回类型: {type(result)}")                  # <class 'MovieReview'>
print(f"片名: {result.title}")
print(f"评分: {result.rating}/10")
print(f"简介: {result.summary}")
print(f"推荐: {'是' if result.recommended else '否'}")
# 如果评分不在 1~10 范围，Pydantic 会直接抛异常，保证数据质量
```



### 4.5 StrOutputParser解析器

StrOutputParser 做的事情就是接收一个 AIMessage 对象，提取其中的 content 属性（纯文本），返回一个字符串。它是 LCEL 链中最常用的解析器，大多数应用场景下，你只需要模型返回的文本内容，不需要多余的消息对象。使用示例如下：

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage

parser = StrOutputParser()

# 单独使用：传入 AIMessage，返回纯字符串
msg = AIMessage(content="这是一条AI回复。")
result = parser.invoke(msg)
print(result)         # 输出: 这是一条AI回复。
print(type(result))   # 输出: <class 'str'>
```

### 4.6 自定义输出解释器

虽然LangChain 内置的解析器覆盖了大部分的场景。但万一你需要特殊格式（比如模型输出是竖线 | 分隔的值、或者 Markdown 表格），你可以继承 BaseOutputParser 自己写一个。自定义输出解释器的使用示例如下：

```python
from langchain_core.output_parsers import BaseOutputParser
from typing import List

class CommaSeparatedListParser(BaseOutputParser[List[str]]):
    """
    自定义解析器：将逗号分隔的文本 → Python 字符串列表。

    举例：
        输入: "苹果, 香蕉, 橘子, 西瓜"
        输出: ['苹果', '香蕉', '橘子', '西瓜']
    """

    def parse(self, text: str) -> List[str]:
        """核心方法：你必须实现这个方法，定义如何把文本转为数据结构"""
        return [item.strip() for item in text.strip().split(",")]

# 使用
parser = CommaSeparatedListParser()
result = parser.parse("苹果, 香蕉, 橘子, 西瓜")
print(result)         # ['苹果', '香蕉', '橘子', '西瓜']
print(type(result))   # <class 'list'>
```

### 4.7 解析器的选择

面对不同的业务需求，不必把所有解析器都试一遍，直接按实际场景对号入座即可：

- **生产级应用，需要稳定可靠的结构化输出**：选 `with_structured_output()` — API 层面 100% 保证格式，不怕模型不听话
- **想兼容多种模型（含本地小模型）**：选 `JsonOutputParser` — 不需要厂商特殊支持，纯 Prompt 约束
- **输出需要复杂校验（范围、格式、业务规则）**：选 `PydanticOutputParser` — Pydantic 内置校验 + 自定义 `@field_validator`
- **只需要模型的文本回复，不关心结构**：选 `StrOutputParser` — 最简单，一行搞定
- **内置的都满足不了，要自定义格式**：选继承 `BaseOutputParser` — 完全自主，想怎么解析就怎么解析

面试题：with_structured_output 跟JsonOutputParser的本质区别？

`answer`：

​	实现机制不同，JsonOutputParser是在Prompt里面写“请输出JSON”，依赖于模型的听话程度，模型不听话就解析失败。with_structured_output是直接调API的原生结构化输出参数，由api的引擎保证格式正确。==**JsonOutputParser是请求，with_structured_output是命令。**==



## 5. LCEL链式调用

之前介绍过提示词模板、大模型、输出解析器。但零件不能散着用，你需要把它们组装成一个完整的工作管道。每多一个步骤就多一行代码，而且类型转换、错误处理都得自己管。LCEL 就是为了解决这些问题而生的。

### 5.1 相关概念

在LCEL中，有几个核心概念，如下所示：

> Runnable（可执行单元）：所有能"被调用"的东西——Prompt 模板、LLM、解析器、甚至整条链——都是一个 Runnable。每个 Runnable 都提供相同的一组方法：.invoke() 单次调用、.batch() 批量处理、.stream() 流式输出。
>
> LCEL：一种声明式语言，用管道符 | 把多个 Runnable 连起来。A | B 的意思是：先执行 A，把 A 的输出作为 B 的输入。                                                
>
> Chain（链）：多个 Runnable 用 | 串起来之后的结果。链本身也是一个 Runnable——这意味着链可以继续拼接、可以像普通组件一样被 .invoke() 调用。

相关执行过程如下所示：

```mermaid
graph LR
    subgraph Runnable["每一步都是 Runnable，统一用 .invoke() 调用"]
        direction LR
        A["用户输入"] --> B["Prompt模板"]
        B -->|".invoke()"| C["LLM调用"]
        C -->|".invoke()"| D["输出解析"]
        D -->|".invoke()"| E["最终结果"]
    end
```

### 5.2 Runnable

三种完全不同的组件，用完全相同的 .invoke() 来调用。如下所示：

```python
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# ============================================================
# 三个不同组件，都支持 .invoke()
# ============================================================

# ① Prompt 模板是 Runnable —— .invoke(变量字典) → PromptValue
prompt = PromptTemplate.from_template("讲一个关于{topic}的笑话")
prompt_result = prompt.invoke({"topic": "程序员"})
print(f"Prompt 是 Runnable，输出类型: {type(prompt_result).__name__}")  # PromptValue

# ② LLM 是 Runnable —— .invoke(字符串) → AIMessage
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
llm_result = llm.invoke("你好，请用一句话介绍你自己。")
print(f"LLM 是 Runnable，输出类型: {type(llm_result).__name__}")       # AIMessage

# ③ 解析器是 Runnable —— .invoke(AIMessage) → str
parser = StrOutputParser()
parser_result = parser.invoke(llm_result)
print(f"Parser 是 Runnable，输出类型: {type(parser_result).__name__}") # str
```

除了invoke，Runnable 接口提供其它的方法集：

>**`invoke(input)`（同步调用）**：给定输入，等待输出，返回结果。使用场景：普通请求。
>
>**`batch(inputs)`（批量调用）**：传入一个输入列表，并发处理，返回结果列表。使用场景：同时翻译 100 句话。
>
>**`stream(input)`（流式调用）**：一个 token 一个 token 地返回，打字机效果。使用场景：聊天界面实时显示。
>
>**`ainvoke(input)`（异步调用）**：和 `invoke` 一样，但不阻塞线程。使用场景：异步 Web 框架（FastAPI）。
>
>**`abatch(inputs)`（异步批量）**：`batch` 的异步版本。使用场景：高并发后端。

### 5.3 LCEL基础语法

LCEL核心语法为“|”，A | B 表示"先执行 A，把 A 的输出传给 B"。使用如下所示：

```python
import os
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

# ============================================================
# 两组件链：prompt | llm（输出类型是 AIMessage）
# ============================================================
prompt = ChatPromptTemplate.from_template("请用{tone}的语气回答：{question}")
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.7,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)

chain_2 = prompt | llm  #先执行左边的东西，把左边东西的输出，自动传给右边东西作为输入
result = chain_2.invoke({"tone": "幽默", "question": "电脑为什么卡了？"})
print(f"两组件链输出类型: {type(result).__name__}")   # AIMessage
print(f"两组件链输出内容: {result.content}\n")

# ============================================================
# 三组件链：prompt | llm | parser（输出类型是 str）
# ============================================================
parser = StrOutputParser()
chain_3 = prompt | llm | parser

result2 = chain_3.invoke({"tone": "严肃", "question": "什么是递归？"})
print(f"三组件链输出类型: {type(result2).__name__}")   # str
print(f"三组件链输出内容: {result2}")
```

整个的执行过程如下所示：

```mermaid
graph TD
    A["chain.invoke({'tone':'幽默', 'question':'电脑为什么卡了？'})"] -->|"第一步：调用 prompt.invoke(变量字典)"| B["prompt.invoke(...) → PromptValue（格式化好的 Prompt）"]
    B -->|"第二步：把 PromptValue 传给 llm.invoke()"| C["llm.invoke(prompt_value) → AIMessage（模型的回复）"]
    C -->|"第三步：把 AIMessage 传给 parser.invoke()"| D["parser.invoke(ai_message) → str（纯文本字符串）"]
```

### 5.5 RunnableSequence顺序流水线

RunnableSequence 是 | 操作符的底层实现。当你写 A | B | C 时，LangChain 在内部就是创建一个 RunnableSequence 对象，把 A、B、C 按顺序串起来。

普通的函数也可以被放进链中，RunnableLambda可以将把普通 Python 函数变成 Runnable，它是一个包装器，它能把任何普通 Python 函数（有输入、有输出）包装成一个 Runnable。包装之后的函数就可以放进 | 链里和其他组件一起用了。

如下所示：

```python
from langchain_core.runnables import RunnableLambda
#包管理器，把普通函数变成Runnable
# ---------- 三个普通 Python 函数 ----------
def to_uppercase(text: str) -> str:
    """第一步：转大写"""
    return text.upper()

def add_emoji(text: str) -> str:
    """第二步：加装饰"""
    return f"🎉 {text} 🎉"

def add_prefix(text: str) -> str:
    """第三步：加前缀"""
    return f"【结果】{text}"

# ---------- 包装成 Runnable，用 | 串起来 ----------
chain = (
    RunnableLambda(to_uppercase)      # ← 普通函数被包装成了 Runnable
    | RunnableLambda(add_emoji)
    | RunnableLambda(add_prefix)
)

result = chain.invoke("hello langchain")
print(result)
# 输出：【结果】🎉 HELLO LANGCHAIN 🎉
```

包装成Runnable，又如下好处：

> 第一，包成 Runnable 之后，这条链可以用 `.batch()` 一次性处理 100 个输入。直接调函数你得写 for 循环。
>
> 第二，包成 Runnable 之后，它可以和 LLM 链无缝拼在一起。

### 5.6 RunnableParallel并行分叉

RunnableParallel 可以把同一个输入同时发送给多个 Runnable，等全部完成后，把结果按 key 合并成一个字典返回。如果需要对同一个输入做多种不同的处理。可以用并行分叉。**有数据依赖就用串行，没有数据依赖用并行。**

并行分叉过程如下：

```mermaid
graph TD
    Input["同一个输入"]
    
    subgraph Parallel["四个分支并发执行，互不阻塞"]
        direction LR
        A["分支A"]
        B["分支B"]
        C["分支C"]
        D["分支D"]
    end
    
    Output["合并为一个字典 {&quot;a&quot;: 结果A, &quot;b&quot;: 结果B, ...}"]
    
    Input --> A & B & C & D
    A & B & C & D --> Output
```

使用示例如下：

```python
from langchain_core.runnables import RunnableLambda, RunnableParallel
#记住：有数据依赖就串行（`|`），没有数据依赖就并行
# ============================================================
# 四个分支，同一个输入，同时执行，结果合并
# ============================================================
parallel_chain = RunnableParallel({
    "char_count": RunnableLambda(lambda text: len(text)),           # 分支1: 算字符数
    "uppercase":  RunnableLambda(lambda text: text.upper()),       # 分支2: 转大写
    "reversed":   RunnableLambda(lambda text: text[::-1]),         # 分支3: 反转
    "word_count": RunnableLambda(lambda text: len(text.split())),  # 分支4: 统计词数
})

result = parallel_chain.invoke("Hello World LangChain")
print(result)
```

在 LCEL 中，{"key": runnable} 这种字典写法会被自动编译为 RunnableParallel({"key": runnable})。也就是说，你不需要显式写 RunnableParallel(...)，写个字典就行。

这个"并行分析 + 汇总比较"的模式，在企业级应用里有个正式名称——Map-Reduce。

- Map 阶段：把大任务拆成多个可以并行的小任务，分头执行。
- Reduce 阶段：把分散的结果汇总成一个完整输出。

### 5.7 RunnablePassthrough

RunnablePassthrough 做的事情就是把输入原封不动地传到输出。使用示例如下：

```python
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# ============================================================
# 经典场景：保留原始数据 + 同时计算新字段
# ============================================================
chain = RunnableParallel({
    "raw_data": RunnablePassthrough(),              # 完整输入，原样保留
    "text_length": lambda x: len(x["text"]),        # 同时计算长度
    "is_long": lambda x: len(x["text"]) > 20,       # 同时判断是否够长
})

result = chain.invoke({"text": "LangChain is a framework for building LLM applications."})
print(result)
# 输出: {
#   'raw_data': {'text': 'LangChain is a framework for building LLM applications.'},
#   'text_length': 55,
#   'is_long': True
# }
# 原始数据和新计算结果都在一个字典里
```

### 5.8 RunnableLambda

RunnableLambda 是一个通用的函数包装器。任何 Python 函数——只要它有输入参数和返回值——包一层 RunnableLambda 就能变成 Runnable，然后放进 | 链里。

### 5.9 三种调用方式

常用的调用方式有三种：invoke、batch和stream，单次请求用 invoke，批量数据用 batch，需要实时反馈（聊天界面）用 stream。

### 5.10 运行时切换参数

有时候你需要同一个链在不同场景下有不同的行为。这个时候可以用 configurable_fields 运行时动态指定参数，同一个链，多种行为。运行时切换参数最大的意义就是**可以让一条链有多种行为**，使用如下：

```python
import os
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import ConfigurableField
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")
#configurable_fields 运行时动态指定参数，同一个链，多种行为。

# temperature 声明为"可配置字段"
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    ).configurable_fields(
    temperature=ConfigurableField(
        id="temperature",
        name="LLM Temperature",
        description="控制输出创造力 (0=精确保守, 1=天马行空)",
    )
)
prompt = ChatPromptTemplate.from_template("写一首关于{topic}的短诗。")
chain = prompt | llm | StrOutputParser()

# 同一个链，不同的 temperature，输出风格完全不同
print("=== temperature=0.1（保守精确）===")
print(chain.invoke(
    {"topic": "春天"},
    config={"configurable": {"temperature": 0.1}}   # ← 运行时指定
))

print("\n=== temperature=0.9（创意奔放）===")
print(chain.invoke(
    {"topic": "春天"},
    config={"configurable": {"temperature": 0.9}}   # ← 运行时指定
))
```

### 5.11 多轮对话

多轮对话解决的是LLM没有记忆的问题，解决方式为每次发 Prompt 的时候，把前面所有的聊天记录也一起塞进去。整体流程如下：

```mermaid
graph TD
    A["用户说一句话"] --> B["从存储中取出之前的对话历史（以 session_id 为 key）"]
    B --> C["把 [历史消息列表] + [当前用户消息] 拼成完整 Prompt"]
    C --> D["发给 LLM → 拿到回复"]
    D --> E["把 [当前用户消息, LLM回复] 追加到存储中，供下次使用"]
```

一个简单的多轮对话Demo如下所示：

```python
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import ChatOpenAI

# ===== 1. 创建会话存储器（生产环境请用 Redis 或数据库）=====
# 每个 session_id 对应一个独立的消息列表
session_store = {}

def get_history(session_id: str) -> list:
    """根据 session_id 获取（或创建）该用户的对话历史"""
    if session_id not in session_store:
        session_store[session_id] = []
    return session_store[session_id]

# ===== 2. 创建 Prompt 模板（注意 MessagesPlaceholder）=====
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个友好的对话助手，用中文回答。"),
    MessagesPlaceholder(variable_name="history"),   # ← 历史消息会被插入到这里
    ("human", "{input}")                            # ← 用户的当前输入
])

# ===== 3. 创建基础链 =====
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.7,
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    api_key=os.environ["OPENAI_API_KEY"],
)
chain = prompt | llm

# ===== 4. 每次调用：取出历史 → 调用模型 → 追加本轮消息 =====
def chat(session_id: str, text: str):
    history = get_history(session_id)
    reply = chain.invoke({"history": history, "input": text})
    history.append(HumanMessage(content=text))
    history.append(AIMessage(content=reply.content))
    return reply

SESSION_ID = "user-001"  # 模拟一个用户的会话 ID

print("=== 第一轮 ===")
r1 = chat(SESSION_ID, "你好，我叫小明，我是一名Python程序员。")
print(f"AI: {r1.content}")

print("\n=== 第二轮（AI 能否记住我的名字和职业？）===")
r2 = chat(SESSION_ID, "我之前说我叫什么名字？我是做什么的？")
print(f"AI: {r2.content}")
# 预期：AI 能答出"小明"和"Python程序员"，因为它看到了第一轮的历史

print("\n=== 第三轮（基于历史继续提问）===")
r3 = chat(SESSION_ID, "帮我推荐3个适合Python程序员学习的进阶方向。")
print(f"AI: {r3.content}")

```

### 5.12 自动重试

在调用模型时，可能会遇到网络抖动、API 暂时不可用等问题。遇到这类问题可以通过自动重试with_retry解决。如下所示：

```python
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
prompt = ChatPromptTemplate.from_template("翻译成英文：{text}")

# .with_retry(stop_after_attempt=3)：失败自动重试，最多3次
chain_with_retry = prompt | llm.with_retry(stop_after_attempt=3) | StrOutputParser()

result = chain_with_retry.invoke({"text": "人工智能正在改变世界"})
print(result)
```

不过自动重试不可以随便使用，只是生成文字这种操作没有安全问题，可以放心使用，但是有的操作会涉及到创建订单或者扣款这类操作，使用自动重试可能会对订单进行重复操作，这种就会有安全问题。

### 5.13 模型回退

在有时候，主模型可能会因为限流、欠费等问题不可用，此时可以设置一个备用的模型，主模型无法调用时会自动切换到备用模型上，如下所示：

```python
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("翻译成英文：{text}")

common = {
    "api_key": os.environ["OPENAI_API_KEY"],
    "base_url": os.getenv("OPENAI_BASE_URL") or None,
    "timeout": 5,
    "max_retries": 1,
}

# 主模型（能力强但可能不稳定）
primary_llm = ChatOpenAI(model=os.environ["OPENAI_MODEL"], **common)

# 备用模型（可另外配置 OPENAI_FALLBACK_MODEL；未配置时仍用主模型演示流程）
fallback_llm = ChatOpenAI(
    model=os.getenv("OPENAI_FALLBACK_MODEL") or os.environ["OPENAI_MODEL"],
    **common,
)

# 自动回退机制
robust_llm = primary_llm.with_fallbacks([fallback_llm])

# 使用时完全不需要关心底层切换
chain = prompt | robust_llm | StrOutputParser()
result = chain.invoke({"text": "人工智能正在改变世界"})
print(result)
```

在实际开发中，自动重试和模型回退可以一起使用，先用自动重试解决瞬时抖动的问题，如果重试之后还是无法调用，则用自动回退。
