课程导入
学习本章前，需要能够阅读 Python 函数、列表、字典、模块导入和简单异常处理。学完后，应能独立完成：
● 配置模型服务，使用 SDK 和 LangChain 发送请求。
● 使用消息列表表达任务要求与对话上下文。
● 区分同步、异步、流式与批量调用。
● 用模板复用提示词，用解析器处理模型输出。
● 定义学习任务的数据结构，校验学习时长等字段。
● 解释 Runnable 统一接口，识别模板、模型和解析器中的可运行对象。
● 使用 LCEL 与 RunnableSequence 进行顺序组合。
● 使用 RunnableParallel 进行并行处理，并将结果交给后续步骤。
课程路线：模型调用与消息 → 提示词模板与输出解析 → Runnable 统一接口 → LCEL 和 RunnableSequence → RunnableParallel 与结果汇总。
一、认识 LangChain
1.1 为什么需要框架
LangChain 是用于开发大语言模型应用的开源框架。它把访问模型、组织提示词、处理结果和连接步骤等工作抽象为可复用组件。
先看一个简单需求：“请解释 Python 字典。”直接调用模型就能得到一段回答。
接下来，需求逐渐增加：回答要适合初学者，每次都包含定义和例子；用户可以替换主题；学习计划需要输出固定字段；同一份笔记需要分别整理知识点和练习建议，最后合成复习提纲。
如果每次重新编写请求和解析逻辑，重复代码会越来越多。LangChain 提供模型、消息、提示词模板、输出解析器和流程组合接口，帮助我们组织这些步骤。
框架负责组织调用，模型负责生成内容。业务规则、事实检查与异常处理仍然由程序和使用者承担。
1.2 模型服务、SDK 与框架
对象	职责	本章中的使用方式
模型服务	执行推理并返回响应	在线模型服务或本机 Ollama
厂商 SDK	按照厂商接口发送请求、读取结果	使用 openai、google-genai
模型集成包	把具体服务适配成框架中的模型对象	使用 langchain-openai、langchain-ollama
LangChain	统一组织模型输入、调用、输出与组合	使用模板、解析器和 Runnable
安装 Python 包只是准备调用工具，还需要可用的模型服务。创建客户端或模型对象通常也不会立即生成回答，执行调用方法时才发送请求。
1.3 安装包与导入名
安装包	常见导入位置	作用
langchain	langchain.chat_models	模型统一初始化入口等
langchain-core	langchain_core.prompts、output_parsers、runnables	模板、解析器和组合组件
langchain-openai	langchain_openai	OpenAI 及相应兼容聊天服务集成
langchain-ollama	langchain_ollama	连接 Ollama
langchain-deepseek	langchain_deepseek	DeepSeek 模型集成
langchain-text-splitters	langchain_text_splitters	文档文本切分
langchain-mcp-adapters	langchain_mcp_adapters	接入 MCP 服务提供的工具
langchain-tests	langchain_tests	集成开发使用的测试套件
langchain-classic	langchain_classic	旧版功能的兼容实现
安装包名称可能包含连字符，导入模块通常使用下划线，二者不要直接互换。本章按实际需要安装依赖，不要求安装所有生态包。
阅读教程时还要看版本和导入路径。本文采用 LangChain 1.x 的模型与 Runnable 接口。固定流程的链式组合仍然有用，不能把某个旧类的变化理解为所有链式组合都不能使用。
思考：只做一次概念解释，是否必须使用框架？当同一套处理步骤需要重复执行时，统一组件有什么价值？
参考：LangChain 概述、v1 版本说明。
二、搭建学习环境
2.1 安装 uv 并创建项目
本章使用 uv 管理 Python 环境和项目依赖。uv 是用于安装依赖和管理 Python 版本的工具，安装依赖比 pip 快，也能自动下载需要的 Python 版本。
新建文件夹 ，用编辑器打开它，并在这个目录中打开 PowerShell。
先确认是否已经安装 uv：
uv --version
如果提示找不到命令，用cc安装：一定要是在你的目录下面执行

2.2 添加依赖并检查导入
用 uv add 添加课程依赖：
uv add "langchain==1.4.10" "langchain-core==1.7.7" "langchain-openai==1.7.4" "python-dotenv==1.2.4" "pydantic==2.14.3"
uv add 会把直接依赖写入 pyproject.toml，解析出完整的依赖集合写入 uv.lock，并创建 .venv 安装依赖。版本固定用于保持课程接口一致。
检查依赖是否可以导入：
uv run python -c "import langchain; print(langchain.__version__)"
uv run 会先按 uv.lock 检查并同步环境，再执行命令，不需要手动激活虚拟环境。打印版本只说明框架可以导入，模型服务是否连通还需要实际请求。

python-dotenv 用来读取配置，pydantic 用来定义和校验字段。若提示 ModuleNotFoundError，先确认命令是在项目目录中执行的；uv run 会使用项目自己的环境。
uv.lock 记录所有直接依赖和间接依赖的精确版本，保证不同机器安装出一致的环境，并同时支持 Windows、macOS 和 Linux。锁文件由 uv 维护，不要手动修改；需要增删依赖时使用 uv add 或 uv remove，环境会在下一次 uv run 时自动同步。本章后续新增依赖时，同样使用 uv add 包名。
参考：创建 uv 项目、管理依赖。
2.3 选择服务并配置 .env
在线调用通常需要 API Key、模型标识和服务地址。服务可以来自模型原厂、云平台或聚合平台。选择课程使用的服务后，先从其控制台确认模型标识、访问权限和 API 地址。
常见服务入口	用于认识哪类服务	接入时查看什么
OpenRouter	提供多模型访问入口的平台	模型名称、认证和请求地址
阿里云百炼	云平台模型服务	地域、服务开通、Key 与兼容接口配置
百度千帆	云平台模型与应用服务	所选模型的接口、权限和调用文档
硅基流动	提供模型 API 的服务平台	模型标识、端点、支持的能力
CloseAI	第三方接口网关入口	实际服务文档、模型标识和对应端点
课程选择一种可用服务完成主线，不要求同时开通这些平台。注册账号、获得调用权限或额度、创建 Key 后，再检查端点和模型是否匹配。控制台中看到某个模型，不代表当前 Key 已有调用权限。
在项目目录中新建 .env：
OPENAI_API_KEY=填写自己的密钥
OPENAI_MODEL=填写账号可调用的模型标识
OPENAI_BASE_URL=
使用 OpenAI 官方服务时可将地址留空；使用兼容服务时填写对方文档给出的完整 API 地址。聊天接口兼容，不代表 Responses、网页搜索和结构化输出也兼容。
.env 放在本机项目目录，在 .gitignore 中加入 .env。可以另外保留不含真实凭据的 .env.example，供其他人了解配置格式。演示时不要展示真实密钥。

vscode里面选择解释器，找不到问下豆包在哪找 Python: Select Interpreter  

2.4 先验证配置读取
将下面代码保存为 01_check_config.py。以后每个完整代码示例都可以单独保存为练习文件，在项目目录中运行。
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

三、完成第一次概念讲解
3.1 直接使用厂商 SDK
任务：把“Python 字典”解释给初学者，包含一句定义和一个小例子。先从最直接的请求开始，观察输入和结果路径。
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
保存为 02_sdk_explain.py，在项目目录中用 uv 运行：
uv run 02_sdk_explain.py
3.2 使用 LangChain 调用同一类任务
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

保存为 03_langchain_explain.py 后运行。ChatOpenAI 创建聊天模型对象，invoke 发出一次完整请求。返回值是消息对象，展示文本时再读取 reply.text。
将主题换成“列表推导式”，要求依旧包含定义和例子。观察请求结构不变，任务内容可以替换；下一步就可以用模板管理这类变化。
3.3 统一初始化入口
直接构造集成类之外，还可以通过 init_chat_model 创建模型对象：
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
model_provider 选择集成，base_url 指定服务地址，model 指定该端点上的模型。使用统一入口仍需安装对应集成包，也仍然受服务权限和能力限制。
创建模型对象时，可以按下面顺序读参数：先确定服务，再确定集成方式和模型标识，最后设置调用限制。
参数	本例配置	传错时可能发生什么
model_provider	openai	选择了不对应当前服务协议的集成
base_url	从 OPENAI_BASE_URL 读取，空值使用默认端点	请求发送到错误地址
api_key	从 OPENAI_API_KEY 读取	当前服务无法认证
model	从 OPENAI_MODEL 读取	端点找不到模型或账号无权限
timeout	60 秒	等待过短容易超时，过长则增加等待
max_retries	最多重试 2 次	失败时可能重复发出请求
ChatOpenAI 直接选择具体集成类，init_chat_model 根据 provider 分派到对应集成。两种写法主要区别在创建入口，后续都可以通过 invoke 接收输入。替换服务时，先单独验证模型对象，再复用模板和解析器。
3.4 请求失败时怎样排查
现象	优先检查
模块找不到	运行与添加依赖是否在同一个项目目录
环境变量缺失	当前目录、.env 文件名与内容是否正确
认证失败	密钥是否属于当前服务，账号是否有权限
模型不存在	API 模型标识是否准确，是否已经开通
地址不存在或连接失败	base_url、网络、代理与服务状态
超时或限流	服务是否繁忙、请求是否过多，不要无限重试
过关练习：修改一个学习主题，重新运行，指出哪一行发送请求、哪一行读取回答。
参考：LangChain 模型、OpenAI Python SDK。
提示词模板（Prompt Templates）
1.1 从一个真实场景出发
假设你在开发一个翻译应用。用户输入"把'你好'翻译成英语"，你需要构造一个 Prompt 发给大模型。
原始做法（不推荐）：每次手动拼字符串。
#  写法一：硬编码 —— 换一种语言就要重写代码
prompt = "把'你好'翻译成英语"

#  写法二：字符串拼接 —— 变量多了很乱，容易出错
text = "你好"
target = "英语"
prompt = "把'" + text + "'翻译成" + target
当你只有一两个变量时，拼接勉强能用。但当变量变多（角色、风格、字数、格式……），手动拼接就变成噩梦了。
提示词模板的做法：把"不变的内容"写成模板，把"要变的内容"用 {变量名} 占位。
# ✅ 提示词模板：固定的写成模板，变化的用 { } 占位
"将以下文本翻译成{target_lang}：\n{text}"
于是核心公式就出来了：
提示词模板（含占位符） + 变量值（字典） = 完整的 Prompt 字符串
1.2 什么是"提示词模板"——正式定义
提示词模板（Prompt Template）是 LangChain 提供的一种工具，它能将 Prompt 中的固定部分（如角色设定、任务说明）与可变部分（如用户输入、动态参数）分离开，通过传入不同变量值，动态生成不同的完整 Prompt。
为什么需要它？四个核心价值：
价值	含义	举例
复用性	一个模板，换参数就能应对不同场景	翻译模板不变，改 target_lang 就行
可维护性	需要改 Prompt 措辞时，只改模板定义处	修改 System Prompt 一处，所有调用自动生效
标准化	团队统一管理所有 Prompt，一目了然	把模板集中放到一个文件，方便 Code Review
工程化	支持 A/B 测试不同 Prompt 版本	同一任务写两版模板，对比效果
1.3 提示词模板的家族全景
LangChain 不是为了复杂而复杂。不同类型的模板解决不同的实际问题。先看整体架构，再逐一击破：
                      BasePromptTemplate（基类）
                            │
           ┌────────────────┼──────────────────┐
           │                │                   │
   StringPromptTemplate  BaseChatPromptTemplate  BaseMessagePromptTemplate
           │                │                       │
    PromptTemplate    ChatPromptTemplate     MessagesPlaceholder
           │
   FewShotPromptTemplate
从上到下四个"叶子节点"就是我们要学的四种模板。它们的关系是：
模板类型	输入	输出	实际场景
PromptTemplate	变量字典	一个纯文本字符串	"翻译XXX为英文"，输出就是一句话，翻译，摘要，分类，不涉及对话的场景
ChatPromptTemplate	变量字典	一个消息列表（含角色）	对话机器人，需要区分 system/human/ai
MessagesPlaceholder	变量字典 + 消息列表	嵌入了历史对话的消息列表	多轮对话中插入前面的聊天记录
FewShotPromptTemplate	变量字典 + 示例集	前面拼了示例的完整 Prompt	让模型照猫画虎，按示例格式回答
它们怎么工作？ 不论哪种模板，内部流程都是相同的三步：
变量值字典（如 {"topic": "AI"}）
      │
      ▼
模板引擎格式化（把 {topic} 替换成 "AI"）
      │
      ▼
生成 PromptValue 对象（一种统一中间格式）
      │
      ▼
交给聊天模型 / LLM
PromptValue 是什么？你可以理解为"格式化后的 Prompt"的通用包装。它聪明的地方在于：如果后面接的是聊天模型，它自动转成消息列表；接的是传统 LLM，它就转成字符串。开发者不用关心这些细节。
1.4 第一种模板：PromptTemplate（字符串模板）
定义：PromptTemplate 是最基础、最简单、也是最常用的模板。它只做一件事——把 {变量} 替换成你传的值，生成一个字符串。
适用场景：单轮文本生成、翻译、摘要、分类等不涉及多轮对话的任务。
两种创建方式与调用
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
💡 新手提示：invoke 是 LangChain 中的"调用"的意思。你可以理解为 .run() 或 .execute()。LangChain 统一用 .invoke() 来调用所有组件（后面讲 LCEL 时会看到为什么这样设计）。
重要概念：Partial Variables（部分变量）
定义：当一个模板有 3 个变量，role,audience,concept但其中某些变量的值总是固定的或可以先确定的，可以用 partial 机制先填好这些变量，返回一个"变量更少"的新模板。这就像"默认参数"。
为什么需要它？ 假设你的模板有四个变量，但其中的 role 和 style 在任何情况下都是固定的。每次 .invoke() 都传这四个值，很麻烦也容易出错。把确定的值提前"锁死"，调用时只传剩余的变量，更简洁也更安全。

partial():让你提前填好那些固定的值，返回一个变量更少的新模板。相当于给模板设了默认参数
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
两种方式怎么选？一个简单决策表：
判断条件	用 partial()	用 partial_variables
固定值来自运行时（环境变量、用户登录信息、配置文件）	✅	❌
固定值是团队约定的常量（"统一用中文回答"）	❌	✅
同一基础模板要派生多个版本（风格A/B/C）	✅	❌
想把默认值写在模板定义处，一看就懂	❌	✅
1.5 第二种模板：ChatPromptTemplate（聊天模板）
定义：ChatPromptTemplate 是专门为对话场景设计的模板。PromptTemplate 只生成一个纯文本字符串，而 ChatPromptTemplate 生成一个消息列表，每条消息都带有"是谁说的"的角色标签。
为什么需要区分角色？ 因为现代大模型（如 GPT-4、Claude）的对话 API 不是接收一个字符串，而是接收一个消息数组。每条消息必须标明角色——是 system（系统指令）、human（用户）、还是 ai（模型之前的回复）。模型会根据角色决定如何解读这条消息。
三种角色及其含义：
角色标识	生成的 Message 对象类型	含义	举例
"system"	SystemMessage	系统级指令，设定 AI 的"人设"和行为边界	"你是一个有10年经验的Python工程师"
"human"	HumanMessage	用户说的话，代表使用者的输入	"请解释什么是装饰器"
"ai"	AIMessage	AI 之前的回复，用于多轮对话中提供上下文	"装饰器是一种..."
基本用法：元组形式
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

# 输出将是：
# [SystemMessage] 你是一个资深Python工程师，回答风格简洁直接。
# [HumanMessage] 请回答关于Python异步编程的问题
# [HumanMessage] asyncio 和 threading 有什么区别？
进阶用法：元组 + Message 对象混用
技巧：固定内容直接用 Message 对象（不需要变量替换），含变量的用元组（花括号里是变量名）。
chat_prompt2 = ChatPromptTemplate.from_messages([
    SystemMessage(content="你是一个有用的AI助手。"),          # 纯固定 → Message 对象
    HumanMessage(content="你好！"),                            # 纯固定 → Message 对象
    AIMessage(content="你好！有什么可以帮你的？"),              # 纯固定 → Message 对象
    ("human", "请用{lang}介绍一下{framework}。")              # 含变量 → 元组
])

messages2 = chat_prompt2.invoke({"lang": "中文", "framework": "LangChain"})
for msg in messages2.messages:
    print(f"[{type(msg).__name__}] {msg.content}")
💡 新手建议：刚入门时统一用元组形式。等熟练了，混用 Message 对象可以使代码更清晰——别人一眼就能看出哪些是固定内容，哪些是动态内容。
1.6 第三种：MessagesPlaceholder（对话历史插槽）
定义：MessagesPlaceholder 是 ChatPromptTemplate 的一个特殊工具，它在模板中预留一个"插槽"，在运行时接收一个消息列表，并把它原样插入到那个位置。
为什么要这个？ 想象一个聊天机器人。用户说"我叫小明"，AI 记住了。然后用户问"我刚才说我叫什么？"。如果 Prompt 里没有历史记录，AI 根本不知道"小明"是谁。
传统做法是手动把历史消息拼进 Prompt 字符串里——这非常麻烦且容易出错。MessagesPlaceholder 优雅地解决了这个问题：你在模板里说"这里放历史记录"，调用时传一个消息列表进去就行。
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
⚠️ 关键规则：history 变量的值必须是一个列表（列表里的元素是 Message 对象）。如果当前没有历史记录，传一个空列表 []，不能传 None 或不传。
语法糖写法（效果完全一样）：
# 简写形式：("placeholder", "{变量名}") 等同于 MessagesPlaceholder(variable_name="变量名")
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是AI助手"),
    ("placeholder", "{history}"),    # ← 等同于 MessagesPlaceholder(variable_name="history")
    ("human", "{input}")
])
1.7 第四种：FewShotPromptTemplate（少样本模板）
定义：FewShotPromptTemplate 是一种"带示例"的模板。它不仅包含 Prompt 指令，还会自动把事先准备好的示例（输入→输出的范例）拼接到 Prompt 里，引导模型按示例的格式和风格来回答。Few-shot 的意思是"给出少量示例来学习"。
解决什么问题？ 有时候你希望模型按特定格式输出。比如做一个"同义词转换器"，你期望：
● 输入"高兴" → 输出"开心"
● 输入"难过" → 输出"悲伤"
如果只写 Prompt "请给出同义词"，模型可能回复你一句完整的解释，而不是一个词。给它几个示例后，它就明白你的期待了——这就是"用示例来教会模型"。
工作流程：FewShotPromptTemplate 把多个东西拼成一条完整的 Prompt：
三个英文：prefix，examples,suffix
[prefix]    ← 引导语："以下是一些同义词转换的例子："
[示例1]     ← 输入: 高兴\n输出: 开心
[示例2]     ← 输入: 难过\n输出: 悲伤
[示例3]     ← 输入: 生气\n输出: 愤怒
[suffix]    ← 实际问题：\n输入: 兴奋\n      输出:
基本使用（不接 LLM，先看 Prompt 长什么样）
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
实际生成的 Prompt 长这样：
以下是一些同义词转换的例子：
输入: 高兴
输出: 开心
输入: 难过
输出: 悲伤
输入: 生气
输出: 愤怒
输入: 美丽
输出: 漂亮
输入: 兴奋
输出:
模型看到最后一行 输入: 兴奋\n输出:，自然就会接着写一个词，而不是一段话。
完整示例：对接 LLM
import os
from pathlib import Path
from langchain_core.prompts import FewShotPromptTemplate, PromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# 示例数据
examples = [
    {"input": "高兴", "output": "开心"},
    {"input": "难过", "output": "悲伤"},
    {"input": "生气", "output": "愤怒"},
]

# 示例格式
example_formatter = PromptTemplate(
    template="输入: {input}\n输出: {output}",
    input_variables=["input", "output"]
)

# 少样本模板
few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_formatter,
    prefix="以下是一些同义词转换的例子：",
    suffix="\n输入: {input}\n输出:",
    input_variables=["input"]
)

# 串接 LLM
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
prompt_value = few_shot_prompt.invoke({"input": "兴奋"})
response = llm.invoke(prompt_value)
print(f"模型输出: {response.content}")
# 预期输出: 激动（或类似的同义词）
1.8 第一章小节
回顾一下四种模板的定位和选择决策：
你的应用场景是？

├── 需要多轮对话（有历史记录）？
│   ├── 是 → ChatPromptTemplate + MessagesPlaceholder
│   └── 否 ↓
│
├── 需要给模型示例？
│   ├── 是 → FewShotPromptTemplate
│   └── 否 ↓
│
├── 是对话场景（需要区分角色）？
│   ├── 是 → ChatPromptTemplate
│   └── 否 → PromptTemplate（最基础）
编号	必须记住的点	一句话说明
①	所有模板的输入输出是统一的	输入变量字典 → 格式化 → 输出 PromptValue
②	PromptTemplate vs ChatPromptTemplate	前者出字符串，后者出消息列表。聊天模型必须用后者
③	partial 的两个时机	partial() 运行时绑定，partial_variables 定义时绑定
④	MessagesPlaceholder 的值必须是列表	传消息列表进去，没有历史就传 []
⑤	FewShot 的结构公式	prefix + 示例1 + 示例2 + ... + suffix
企业中怎么用——提示词模板实战场景
场景 1：多版本 Prompt A/B 测试
电商公司的商品描述生成器有两版 Prompt——版本A强调"功能参数"，版本B强调"使用场景"。用 PromptTemplate 可以这样管理：
# 两个版本的模板（可放在配置文件或数据库中）
prompt_vA = PromptTemplate.from_template("描述商品{name}的功能参数，突出{feature}")
prompt_vB = PromptTemplate.from_template("描述商品{name}的使用场景，像讲故事一样介绍{feature}")

# 根据 A/B 实验分组决定用哪个版本
def get_prompt(experiment_group: str):
    return prompt_vA if experiment_group == "A" else prompt_vB
场景 2：客服系统统一管理所有 Prompt
一个客服系统有 20+ 种场景（退款、投诉、咨询、催单……）。如果 Prompt 散落在代码各处，改一个措辞得翻遍仓库。企业中通常把模板集中在配置中心：
# prompts_config.py —— 全公司统一的 Prompt 管理文件
PROMPTS = {
    "refund": ChatPromptTemplate.from_messages([
        ("system", "你是一个退款处理专员。公司退款政策：{policy}"),
        ("human", "用户诉求：{request}\n订单信息：{order}")
    ]),
    "complaint": ChatPromptTemplate.from_messages([
        ("system", "你是一个投诉处理专员，态度温和、有同理心。"),
        ("human", "投诉内容：{content}\n用户等级：{vip_level}")
    ]),
    # ... 18 个其他场景
}
面试中常被问到的：
PromptTemplate 和 ChatPromptTemplate 的区别是什么？
这是最基础的题，但很多人答不到点上。你要能说出"前者生成纯字符串，后者生成带角色的消息列表"。还要补充：如果用聊天模型（ChatOpenAI、ChatAnthropic），必须用 ChatPromptTemplate，因为这些模型的 API 接收的是消息数组而不是纯文本。
partial() 和 partial_variables 有什么区别？
答案就四个字——"运行时 vs 定义时"。能各举一个例子就更好了：partial() 适合值来自配置文件或环境变量的场景，partial_variables 适合团队约定的常量。
MessagesPlaceholder 的 variable_name 参数有什么作用？它指定了调用 .invoke() 时，字典里哪个 key 对应的值会被插入到模板中。而且传入的值必须是消息列表类型。
四、输出解析器
4.1 为什么需要输出解析器——问题的本质
大模型最擅长的输出是自然语言（一段文字）。但在实际项目中，你通常需要机器能"看懂"的格式——能用 if 判断、能存数据库、能传给下一个程序处理。
# ❌ 模型返回的是自然语言，程序很难处理
response = "这部电影《星际穿越》评分是9.5分，我推荐观看"
# 你想取出"9.5"这个数字？得写正则或字符串解析，脆弱且麻烦

# ✅ 我们希望模型直接返回结构化的 JSON
response = '{"title": "星际穿越", "rating": 9.5, "recommended": true}'
# 程序拿到就能用：data["rating"]、data["title"]……
输出解析器（Output Parser） 就是解决这个问题的——它负责把大模型吐出来的自然语言文本，转换成 Python 中可以直接使用的结构化数据（字典、对象、列表等）。
两种实现策略对比：
策略	怎么做的	可靠性	适用场景
Prompt 约束	在 Prompt 里写"请输出 JSON"，模型按要求输出后再解析	中等，取决于模型是否听话	任何模型都能用，兼容性好
厂商原生能力	调用 API 时传一个"输出结构"参数，API 层面强制保证	高，格式由厂商保证	需要 OpenAI、Google 等厂商支持
下面逐一学习两种策略的具体实现。
4.2 策略一：JsonOutputParser（通过 Prompt 约束模型输出 JSON）
定义：JsonOutputParser 通过 Pydantic 结构定义目标格式 → 自动生成"格式说明文字" → 把这段文字注入 System Prompt → 引导模型按格式输出 JSON → 解析 JSON 字符串为 Python 字典。
五个步骤的工作流水线：
定义 Pydantic 类（描述你想要什么字段）
    │
    ▼
创建 JsonOutputParser（传入你的 Pydantic 类）
    │
    ▼
parser.get_format_instructions() → 生成格式说明文字
    │
    ▼
把格式说明放进 System Prompt → 发给 LLM → LLM 按要求输出 JSON 文本
    │
    ▼
parser.invoke(LLM的返回) → 把 JSON 文本解析成 Python dict
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

# ---------- Step 1: 用 Pydantic 定义你想要的输出结构 ----------
# Pydantic 是什么？下面 2.4 节会详细讲。这里先理解为"用类来定义数据格式"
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
⚠️ 关于 partial 参数：
● partial=True（宽松模式）：用于流式输出场景。模型一边生成，你一边解析还没写完的 JSON。如果某段不完整，返回 None，不报错。
● partial=False（默认/严格模式）：用于最终结果场景。要求 JSON 必须完整合法，否则抛出 OutputParserException。
● 如果你刚入门，用默认的 False 就行。只有写流式聊天应用时才需要 True。
⚠️ JsonOutputParser 的局限性：它依赖模型"听懂"格式说明。如果模型太小或 prompt 写得太弱，可能输出不合法的 JSON（缺括号、多了文字等），导致解析失败。这就是为什么生产级应用更推荐下一节的方案。
4.3 策略二：with_structured_output（厂商原生，强烈推荐）
定义：with_structured_output() 是 LangChain 提供的一个方法。它不是通过 Prompt 去"请求"模型输出 JSON，而是直接告诉 API"请把结果按这个结构返回给我"。底层调用的是各厂商 API 的原生结构化输出功能，由 API 本身来保证输出格式的正确性。
● JsonOutputParser → 你在 Prompt 里写"求求你输出 JSON"，模型可能听话，也可能不听话
● with_structured_output → 你在 API 层签了合同，厂商引擎强制按你的格式返回
和 JsonOutputParser 的本质区别：
对比维度	JsonOutputParser	with_structured_output
实现原理	写 Prompt → 模型"听劝"输出 JSON → 解析	调 API 参数 → 厂商引擎强制约束 → 直接返回
格式保证	依赖模型听话程度	API 层面 100% 保证
返回类型	Python dict（普通字典）	Pydantic 对象（带类型、可 访问）
适用模型	任何模型	需厂商支持（OpenAI、Anthropic、Google 等）
说明：本课程使用 DeepSeek 的 OpenAI 兼容接口，它的原生结构化输出（json_schema）暂不可用，调用时要显式指定 method="function_calling"；OpenAI 官方接口可以省略该参数。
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
📌 最重要的优势——厂商切换：假设未来你把模型从 OpenAI 换成 Anthropic 的 Claude，只需要把 ChatOpenAI(...) 改成 ChatAnthropic(...)，后面的 with_structured_output 调用方式一行都不用改。这就是 LangChain 做统一封装的威力——上层代码与底层模型解耦。
4.4 PydanticOutputParser —— 带数据校验的结构化输出
在深入 PydanticOutputParser 之前，必须先把 Pydantic 本身讲清楚，因为它是整个 LangChain 输出解析体系的基础。
4.4.1 什么是 Pydantic？（零基础也能懂）
Pydantic 是 Python 中最流行的数据验证库。它让你用 Python 的类型注解（如 name: str、age: int）来定义一个"数据模具"（Model），然后用这个模具来确保数据格式正确。
一个生活类比：Pydantic 就像一个"安检门"。你定义了什么能过（age 必须是整数且 ≥0），数据进来时安检门会自动检查。不合格的当场拦下，格式不对的（如字符串 "30"）自动帮你转换。
为什么 LangChain 要依赖 Pydantic？ 因为你要告诉大模型"请按这个格式输出"，而"这个格式"需要用一种结构化的方式描述。Pydantic 是 Python 生态里描述数据结构最自然的方式，而且它生成的 JSON Schema 能被 API 直接使用。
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
Pydantic 核心能力小结：
能力	说明	例子
类型校验	传入的类型必须和声明的类型匹配	name: str → 传 123 会报错
自动转换	能合理转换的类型自动处理	age: int → 传 "30" 自动转 int
约束条件	Field() 里可以加范围、正则等约束	Field(ge=1, le=10) 限制 1~10
自定义校验	@field_validator 写任意校验逻辑	检查邮箱是否有 @
JSON Schema	自动生成 JSON Schema 供 API 使用	User.model_json_schema()
4.4.2 PydanticOutputParser 实战
定义：PydanticOutputParser 是 JsonOutputParser 的升级版。它同样通过 Prompt 引导模型输出 JSON 文本，但解析时不只是转成字典，而是执行完整的 Pydantic 校验过程——类型转换 + 约束检查 + 自定义校验器——返回一个真正的 Pydantic 对象。
一句话区分：JsonOutputParser → 返回 dict；PydanticOutputParser → 返回 BaseModel 实例（带 @field_validator 校验）。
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
4.5 最简单的解析器：StrOutputParser
定义：StrOutputParser 做的事情极其简单——接收一个 AIMessage 对象，提取其中的 .content 属性（纯文本），返回一个字符串。
它是 LCEL 链中最常用的解析器。因为大多数应用场景下，你只需要模型返回的文本内容，不需要多余的消息对象。
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage

parser = StrOutputParser()

# 单独使用：传入 AIMessage，返回纯字符串
msg = AIMessage(content="这是一条AI回复。")
result = parser.invoke(msg)
print(result)         # 输出: 这是一条AI回复。
print(type(result))   # 输出: <class 'str'>

# 在链中使用（典型模式）：
# chain = prompt | llm | StrOutputParser()
# 最后一步自动把 AIMessage → str，使用者拿到的是干净文本
4.6 自定义输出解析器
LangChain 内置的解析器覆盖了 90% 的场景。但万一你需要特殊格式（比如模型输出是竖线 | 分隔的值、或者 Markdown 表格），你可以继承 BaseOutputParser 自己写一个。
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
💡 编写自定义解析器的规则：只需要继承 BaseOutputParser，然后实现 parse(self, text: str) 方法。输入是模型的原始文本，输出是你想要的任何 Python 对象。
4.7 解析器选型决策指南
你的场景	你应该选	选的核心理由
生产级应用，需要稳定可靠的结构化输出	with_structured_output()	API 层面 100% 保证格式，不怕模型不听话
想兼容多种模型（含本地小模型）	JsonOutputParser	不需要厂商特殊支持，纯 Prompt 约束
输出需要复杂校验（范围、格式、业务规则）	PydanticOutputParser	Pydantic 内置校验 + 自定义 @field_validator
只需要模型的文本回复，不关心结构	StrOutputParser	最简单，一行搞定
内置的都满足不了，要自定义格式	继承 BaseOutputParser	完全自主，想怎么解析就怎么解析
第二章核心知识点
编号	必须记住的点	一句话说明
①	两种策略的取舍	Prompt约束通用但不可靠，厂商原生可靠但要厂商支持
②	Pydantic 是基础设施	用 BaseModel 定义数据、用 Field() 加约束、用 @field_validator 自定义校验
③	with_structured_output 是首选	生产环境必选，返回 Pydantic 对象，换模型代码不变
④	PydanticOutputParser vs JsonOutputParser	前者返回 Pydantic 对象（带校验），后者返回普通 dict
⑤	StrOutputParser 是最常用的	只需要纯文本时用它，LCEL 链标配
面试题：
with_structured_output 跟JsonOutputParser的本质区别？
答案：实现机制不同，JsonOutputParser是在Prompt里面写“请输出JSON”，依赖于模型的听话程度，模型不听话就解析失败。with_structured_output是直接调API的原生结构化输出参数，由api的引擎保证格式正确。JsonOutputParser是请求，with_structured_output是命令。
企业中怎么用——输出解析器实战场景
场景：AI 简历筛选系统
招聘平台每天收到上万份简历，需要从 PDF/Word 中提取出结构化信息，供搜索和筛选。
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI

class ResumeInfo(BaseModel):
    """简历结构化信息"""
    name: str = Field(description="候选人姓名")
    years_of_experience: int = Field(description="工作年限", ge=0, le=50)
    skills: list[str] = Field(description="技能标签列表")
    education: str = Field(description="最高学历，如'本科'、'硕士'、'博士'")
    last_company: str | None = Field(description="最近一家公司名称")
    expected_salary: str | None = Field(description="期望薪资范围")
    is_remote_preferred: bool = Field(description="是否偏好远程办公")
    summary: str = Field(description="候选人一句话概述")

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)

# 一条链搞定：简历文本 → 结构化数据
# 兼容接口使用函数调用模式；OpenAI 官方接口可省略 method
resume_extractor = llm.with_structured_output(schema=ResumeInfo, method="function_calling")

# 模拟批量处理
resumes = [
    "张三，5年Java开发经验，本科，上一家是字节跳动，期望25k-35k",
    "李四，应届硕士，Python和机器学习，期望远程办公，上一家是微软实习",
]
for resume_text in resumes:
    info = resume_extractor.invoke(resume_text)
    print(f"{info.name}: {info.years_of_experience}年经验, {', '.join(info.skills)}")
    # 存入数据库 → 搜索 "years>3 AND skills包含Python" 就很简单了
五、LCEL 链式调用
5.1 背景：为什么需要"链"？
前面两章我们学了很多"零件"——提示词模板（造 Prompt 的）、大模型（思考的）、输出解析器（整理输出的）。但零件不能散着用，你需要把它们组装成一个完整的工作管道。
在 LangChain 出现之前，组装这些零件需要写大量胶水代码：
# ❌ 没有 LCEL 之前，你需要手动串联：
prompt_value = prompt.invoke({"topic": "AI"})
ai_message = llm.invoke(prompt_value)
result_text = parser.invoke(ai_message)
每多一个步骤就多一行代码，而且类型转换、错误处理都得自己管。
LCEL（LangChain Expression Language） 就是为了消灭这些胶水代码而生的。
5.2 三个核心概念——Chain、Runnable、LCEL
Runnable（可执行单元）：LangChain 最底层的抽象。所有能"被调用"的东西——Prompt 模板、LLM、解析器、甚至整条链——都是一个 Runnable。每个 Runnable 都提供相同的一组方法：.invoke() 单次调用、.batch() 批量处理、.stream() 流式输出。
打个比方：Runnable 就像一个"统一插头"。不管是充电器、台灯还是电脑，只要插头一样，就能插进同一个插座。同理，不管你是 Prompt 模板还是 LLM 还是解析器，只要都是 Runnable，就能用同样的方式调用和组合。
LCEL（LangChain 表达式语言）：一种声明式语言，用管道符 | 把多个 Runnable 连起来。A | B 的意思是：先执行 A，把 A 的输出作为 B 的输入。
Chain（链）：多个 Runnable 用 | 串起来之后的结果。链本身也是一个 Runnable——这意味着链可以继续拼接、可以像普通组件一样被 .invoke() 调用。
用户输入 → Prompt模板 → LLM调用 → 输出解析 → 最终结果
  ↑           ↑            ↑          ↑
  │     .invoke()     .invoke()   .invoke()
  │
  每一步都是 Runnable，统一用 .invoke() 调用
5.3 Runnable 的统一接口——为什么所有组件都是 Runnable
先验证一下：三种完全不同的组件，用完全相同的 .invoke() 来调用。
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
Runnable 接口提供的完整方法集：
方法	全称	作用	使用场景
invoke(input)	同步调用	给定输入，等待输出，返回结果	普通请求
batch(inputs)	批量调用	传入一个输入列表，并发处理，返回结果列表	同时翻译 100 句话
stream(input)	流式调用	一个 token 一个 token 地返回，打字机效果	聊天界面实时显示
ainvoke(input)	异步调用	和 invoke 一样，但不阻塞线程	异步 Web 框架（FastAPI）
abatch(inputs)	异步批量	batch 的异步版本	高并发后端
5.4 LCEL 基础语法——管道符 | 的力量
核心语法：A | B 表示"先执行 A，把 A 的输出传给 B"。
这是 LCEL 中唯一需要记住的操作符。三个组件串成一个完整的生产流水线：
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
内部执行流程（链在背后做了什么）：
chain.invoke({"tone":"幽默", "question":"电脑为什么卡了？"})
        │
        ▼ 第一步：调用 prompt.invoke(变量字典)
  prompt.invoke(...)         → PromptValue（格式化好的 Prompt）
        │
        ▼ 第二步：把 PromptValue 传给 llm.invoke()
  llm.invoke(prompt_value)   → AIMessage（模型的回复）
        │
        ▼ 第三步：把 AIMessage 传给 parser.invoke()
  parser.invoke(ai_message)  → str（纯文本字符串）
💡 核心认知：chain = prompt | llm | parser 本身就是三行胶水代码的等价形式，但更简洁、更不容易出错。而且 chain 本身也是 Runnable，你还可以继续用 | 往后面接更多组件。
5.5 RunnableSequence —— 顺序流水线
定义：RunnableSequence 是 | 操作符的底层实现。当你写 A | B | C 时，LangChain 在内部就是创建一个 RunnableSequence 对象，把 A、B、C 按顺序串起来。
RunnableLambda —— 把普通 Python 函数变成 Runnable：
RunnableLambda 是一个包装器，它能把任何普通 Python 函数（有输入、有输出）包装成一个 Runnable。包装之后的函数就可以放进 | 链里和其他组件一起用了。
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
#和直接调函数有什么区别，为什么要包装成Runnable
#第一，包成 Runnable 之后，这条链可以用 .batch() 一次性处理 100 个输入。直接调函数你得写 for 循环。
#第二，包成 Runnable 之后，它可以和 LLM 链无缝拼在一起。比如：
#preprocess = RunnableLambda(clean_text)
#main_chain = preprocess | prompt | llm | StrOutputParser()
#就是连接"你的代码"和"LangChain 框架"的桥梁
这和直接调用三个函数有什么区别？区别在于：作为 Runnable，这些函数可以被放进任何链中、可以用 .batch() 批量调用、可以用 .stream() 流式输出——它们享受了 LangChain 框架提供的全部基础设施。
5.6 RunnableParallel —— 并行分叉（同时干多个活）
定义：RunnableParallel 可以把同一个输入同时发送给多个 Runnable，等全部完成后，把结果按 key 合并成一个字典返回。
适用场景：你需要对同一个输入做多种不同的处理。比如对一篇文章同时做"情感分析"和"关键词提取"——这两个任务互不依赖，完全可以用并行加速。
工作原理（三步）：
        同一个输入
            │
    ┌───────┼───────┬───────┐
    ▼       ▼       ▼       ▼
  分支A   分支B   分支C   分支D    ← 四个分支并发执行，互不阻塞
    │       │       │       │
    └───────┴───────┴───────┘
            │
            ▼
    合并为一个字典 {"a": 结果A, "b": 结果B, ...}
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
# 输出:
#  {'char_count': 21, 'uppercase': 'HELLO WORLD LANGCHAIN', 'reversed': 'niahCgnaL dlroW olleH', 'word_count': 3}
💡 字典语法糖：在 LCEL 中，{"key": runnable} 这种字典写法会被自动编译为 RunnableParallel({"key": runnable})。也就是说，你不需要显式写 RunnableParallel(...)，写个字典就行。
记住：有数据依赖就串行（|），没有数据依赖就并行
实战案例：并行分析诗歌，再汇总比较
这是一个"先并行、后汇总"的经典模式：两个分析链各自独立运行（互不依赖），结果都出来后交给汇总链做比较。
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0.7,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)

poem = "菩提本无树，明镜亦非台。本来无一物，何处惹尘埃。"

# ===== 分支链 1：分析含义 =====
meaning_chain = (
    PromptTemplate.from_template("对这首诗做赏析，重点分析其**含义**：\n{poem}")
    | llm
    | StrOutputParser()
)

# ===== 分支链 2：分析意境 =====
imagery_chain = (
    PromptTemplate.from_template("对这首诗做赏析，重点分析其**意境**：\n{poem}")
    | llm
    | StrOutputParser()
)

# ===== 汇总链：对比两种赏析 =====
compare_chain = (
    PromptTemplate.from_template(
        "以下是同一首诗的两种赏析：\n\n"
        "【含义层面】\n{meaning}\n\n"
        "【意境层面】\n{imagery}\n\n"
        "请比较这两种赏析，指出它们各自的洞察力，并说明哪个角度更深刻。"
    )
    | llm
    | StrOutputParser()
)

# ===== 完整链：先并行 → 后汇总 =====
full_chain = {
    "meaning": meaning_chain,     # ← 两个分支会自动并发执行
    "imagery": imagery_chain,
} | compare_chain                 # ← 等两个分支都完成后，再跑汇总

print("======= 并行分析 + 汇总比较 =======")
result = full_chain.invoke({"poem": poem})
print(result)
执行时间线：
时间 ──────────────────────────────────────────────►

meaning_chain:  [========== 运行中 ==========] 完成
imagery_chain:  [========== 运行中 ==========] 完成
                                  │
                                  ▼
compare_chain:                    [=========== 汇总 ===========] 完成
                                  ↑
                          两个分支都完成，汇总才开始
⚠️ 注意：各分支是相互独立的。如果分支 B 需要分支 A 的结果，那你应该用顺序链（|），而不是并行分叉。
这个案例的架构价值
这个"并行分析 + 汇总比较"的模式，在企业级应用里有个正式名称——Map-Reduce。
● Map 阶段：把大任务拆成多个可以并行的小任务（这里是的含义分析和意境分析），分头执行。
● Reduce 阶段：把分散的结果汇总成一个完整输出（这里的比较总结）。
5.7 RunnablePassthrough —— "原样传递"的妙用
定义：RunnablePassthrough 做的事情就是把输入原封不动地传到输出。它本身似乎没什么用，但在组合链中它是一个重要的工具——让你在添加新字段的同时，保留原始数据。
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
RAG 场景模拟（重要！实际项目中非常常见）
RAG（Retrieval-Augmented Generation，检索增强生成） 是目前最主流的 LLM 应用模式：先从知识库中检索相关文档，再把文档和用户问题一起发给 LLM。下面的代码模拟了这一流程。
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# ---------- 模拟知识库检索 ----------
def retrieve_context(query: str) -> str:
    """根据用户问题，从知识库中检索相关文档。这里用字典模拟。"""
    fake_knowledge_base = {
        "Python": "Python 由 Guido van Rossum 于1991年发布，是解释型、面向对象的高级编程语言。",
        "LangChain": "LangChain 是构建大语言模型(LLM)应用的开源框架，核心是链式调用和 Agent。",
        "RAG": "RAG（检索增强生成）结合信息检索与文本生成，让 LLM 回答更准确、更实时。",
    }
    for keyword, content in fake_knowledge_base.items():
        if keyword.lower() in query.lower():
            return content
    return "未找到相关背景信息。"

# ---------- 构建 RAG 链 ----------
prompt = ChatPromptTemplate.from_template(
    """请根据以下背景信息回答用户问题。

背景信息：
{context}

用户问题：{question}

回答时请引用背景信息中的关键事实。"""
)

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)

rag_chain = (
    {
        "context": lambda x: retrieve_context(x["question"]),  # 检索相关文档
        "question": lambda x: x["question"],                    # 用户问题原样传递
    }
    | prompt
    | llm
    | StrOutputParser()
)

result = rag_chain.invoke({"question": "什么是RAG？"})
print(result)
📌 这个 RAG 链的结构就是"并行分叉"的经典应用：context 和 question 两个分支同时构建，然后合并传给 Prompt。
5.8 RunnableLambda —— 把任何函数变成链的一环
定义：RunnableLambda 是一个通用的函数包装器。任何 Python 函数——只要它有输入参数和返回值——包一层 RunnableLambda 就能变成 Runnable，然后放进 | 链里。
from langchain_core.runnables import RunnableLambda

# ---------- 写几个普通函数 ----------
def extract_domain(url: str) -> str:
    """从完整 URL 中提取出域名部分"""
    # "https://www.example.com/path" → "www.example.com"
    return url.split("//")[-1].split("/")[0]

def add_protocol(domain: str) -> str:
    """给域名加上 https:// 前缀"""
    return f"https://{domain}"

# ---------- 包装为 Runnable 并串成链 ----------
extractor = RunnableLambda(extract_domain)
adder = RunnableLambda(add_protocol)

url_pipeline = extractor | adder

# ---------- 调用 ----------
result = url_pipeline.invoke("https://www.example.com/path/to/page")
print(result)  # https://www.example.com
实际应用场景：几乎任何"数据预处理"或"结果后处理"都能用 RunnableLambda 实现。截断过长的文本、过滤敏感词、格式化输出……你的自定义业务逻辑都能无缝集成。
5.9 批量调用与流式输出：.invoke()、.batch()、.stream()
import os
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
prompt = ChatPromptTemplate.from_template("用一句话介绍：{topic}")
chain = prompt | llm | StrOutputParser()

# ===== 1. invoke —— 单次调用 =====
result = chain.invoke({"topic": "LangChain"})
print(f"单次调用: {result}\n")  #程序会卡在这里等 AI 返回

# ===== 2. batch —— 批量并发调用 =====
# 传一个列表，LangChain 自动并发处理所有输入
topics = ["Python", "JavaScript", "Golang", "Rust", "TypeScript"]
#[{"topic": "Python"}, {"topic": "JavaScript"}, {"topic": "Golang"}, {"topic": "Rust"}, {"topic": "TypeScript"}]
results = chain.batch([{"topic": t} for t in topics])
print(f"批量并发调用: {results}\n")
for topic, res in zip(topics, results):
    print(f"{topic}: {res}\n")

# ===== 3. stream —— 流式输出（打字机效果）=====
print("流式输出: ", end="", flush=True)
for chunk in chain.stream({"topic": "人工智能"}):
    print(chunk, end="", flush=True)   # 一个 token 一个 token 地打印
print()  # 最后的换行
💡 三种方法的选择：单次请求用 invoke，批量数据用 batch，需要实时反馈（聊天界面）用 stream。
5.10 运行时切换参数（Configurable Fields）一条链有多种行为
有时候你需要同一个链在不同场景下有不同的行为。比如"白天模式用精确输出（temperature=0），晚上模式用创意输出（temperature=0.9）"。你不需要创建两个链，可以用 configurable_fields 运行时动态指定参数，同一个链，多种行为。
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
5.11 多轮对话——让链记住上下文
这可能是整个课件中最复杂但也最重要的部分，因为它直接关系到你能不能写出一个真正的聊天机器人。
核心问题：LLM 本身没有记忆。你问"我叫什么"，它不知道——除非你把前面说过的话也放进 Prompt 里。下面用 session_id + 消息列表来管理这件事，逻辑清楚，也不依赖已弃用的旧接口。
本质就是：每次发 Prompt 的时候，把前面所有的聊天记录也一起塞进去
整体流程：
用户说一句话
     │
     ▼
从存储中取出之前的对话历史（以 session_id 为 key）
     │
     ▼
把 [历史消息列表] + [当前用户消息] 拼成完整 Prompt
     │
     ▼
发给 LLM → 拿到回复
     │
     ▼
把 [当前用户消息, LLM回复] 追加到存储中，供下次使用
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
💡 关键理解：
● session_id 是区分不同用户（或不同会话）的唯一标识。换一个 session_id，历史就清空了
● 每次调用后必须把本轮的用户消息和模型回复追加进历史，否则下一轮模型仍然"失忆"
● 这里用普通字典把历史保存在内存中，程序重启就丢了。生产环境请换成 Redis、PostgreSQL 等持久化方案；LangChain 1.x 的智能体记忆推荐使用 LangGraph 的持久化（checkpointer）能力
第三章核心知识点
编号	必须记住的点	一句话说明
①	Runnable 是统一接口	所有组件都用 invoke/batch/stream，这是 LCEL 的基础
②	| 管道符	顺序连接
③	{} 字典 = 并行分叉	同一输入广播到所有分支，并发执行，合并为字典
④	RunnablePassthrough = 原样传递	用在并行结构中保留原始数据
⑤	RunnableLambda = 函数包装	任何 Python 函数包一层就能放进链
⑥	历史管理的关键	session_id 隔离会话；每次调用把历史消息列表传给 MessagesPlaceholder，调用后追加本轮消息
企业中怎么用——LCEL 实战场景
场景：自动化日报/周报生成 Map-Reduce
企业管理者需要每周汇总各部门的工作成果，生成一份完整的周报。手工整理费时费力，用 LCEL 可以自动化：
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# 从 .env 读取 OPENAI_API_KEY / OPENAI_MODEL / OPENAI_BASE_URL
load_dotenv(Path(__file__).resolve().parent / ".env")

llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
    temperature=0.3,
)

# 假设三个部门各自提交了原始工作记录
departments = {
    "研发部": "完成用户模块重构，修复3个P0 Bug，上线新版搜索功能",
    "市场部": "投放了2个SEM渠道，新增注册用户500人，完成竞品分析报告",
    "运营部": "处理客服工单200条，更新FAQ文档，举办1场线上用户沙龙",
}

# ===== 并行生成各部门小节 =====
section_chains = {}
for dept_name, raw_log in departments.items():
    section_chains[dept_name] = (
        # 每个分支收到的都是整体输入，先用自己的部门名取出属于自己那份 {dept, log}
        RunnableLambda(lambda x, d=dept_name: x[d])
        | ChatPromptTemplate.from_template(
            "将以下{dept}的工作记录整理为周报小节，包含：核心成果、关键数据、下周计划。\n原始记录：{log}"
        )
        | llm
        | StrOutputParser()
    )

# ===== 汇总链：合并所有部门小节 → 生成完整周报 =====
summary_chain = (
    ChatPromptTemplate.from_template(
        "你是CEO助理。请将以下各部门周报小节汇总成一份完整周报，格式：\n"
        "一、本周亮点\n二、各部门工作\n{dept_sections}\n三、下周重点\n四、风险与问题"
    )
    | llm
    | StrOutputParser()
)

# ===== 完整链：先并行生成各部门小节 → 再汇总 =====
# 用与模板中 {dept_sections} 同名的 key 包一层，并行结果才会被填进汇总模板
report_chain = {"dept_sections": section_chains} | summary_chain

# 传入各部门日志
result = report_chain.invoke({
    dept: {"dept": dept, "log": log}
    for dept, log in departments.items()
})
print(result)
这个模式就是经典的 Map-Reduce：并行处理每个部门（Map）→ 汇总为一个整体（Reduce）。
💡 用到的知识点：RunnableParallel（并行Map）、|（顺序Reduce）、ChatPromptTemplate、StrOutputParser。
六、进阶技巧：让应用更健壮
6.1 自动重试（with_retry）
网络抖动、API 暂时不可用……这些在线上环境中很正常。与其让你的程序崩溃，不如让它自动重试几次：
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
6.2 模型回退 / Fallback（主模型故障，备用顶上） .with_fallbacks
主模型可能因为限流、欠费等临时不可用。可以设一个备用模型，主模型失败时自动切换，调用方毫无感知：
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
七、核心总结
7.1 三大组件全景关系图
┌──────────────────────────────────────────────────────────────────┐
│                        一个完整的 LCEL 链                          │
│                                                                   │
│     chain = prompt | llm | parser                                 │
│                                                                   │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐      │
│  │ Prompt       │────▶│ LLM          │────▶│ Output Parser│      │
│  │ Template     │     │ (大模型)      │     │ (输出解析器)  │      │
│  │              │     │              │     │              │      │
│  │ 输入：字典   │     │ 输入：Prompt │     │ 输入：AIMsg  │      │
│  │ 输出：Prompt │     │ 输出：AIMsg  │     │ 输出：结构化  │      │
│  │ Value        │     │              │     │ 数据          │      │
│  └──────────────┘     └──────────────┘     └──────────────┘      │
│                                                                   │
│  所有组件都是 Runnable，统一接口：invoke / batch / stream         │
└──────────────────────────────────────────────────────────────────┘
7.2 知识地图
LangChain 核心组件
│
├── 提示词模板（管"输入"）
│   ├── PromptTemplate          → 最简单的字符串模板
│   ├── ChatPromptTemplate      → 带角色的对话模板
│   ├── MessagesPlaceholder     → 对话历史插槽
│   └── FewShotPromptTemplate   → 自动拼接示例
│
├── 输出解析器（管"输出"）
│   ├── with_structured_output  → ⭐首选，厂商原生保证
│   ├── JsonOutputParser        → Prompt 约束，通用兼容
│   ├── PydanticOutputParser    → 带校验的结构化输出
│   ├── StrOutputParser         → 最简单的纯文本提取
│   └── BaseOutputParser        → 自定义解析器基类
│
└── LCEL 链式调用（管"串联"）
    ├── | 管道符                 → 顺序连接
    ├── RunnableParallel / {}   → 并行分叉
    ├── RunnablePassthrough     → 原样传递
    ├── RunnableLambda          → 自定义函数包装
    └── MessagesPlaceholder + 会话存储 → 多轮对话管理
7.3 API 速查表
你要做什么	代码方案
简单文本 Prompt	PromptTemplate.from_template("请翻译：{text}")
对话 Prompt（含角色）	ChatPromptTemplate.from_messages([("system", "..."), ("human", "{q}")])
插入对话历史	MessagesPlaceholder(variable_name="history")
给模型示例做少样本学习	FewShotPromptTemplate(examples=..., example_prompt=..., ...)
模型返回纯文本	chain = prompt | llm | StrOutputParser()
模型返回 JSON 字典	JsonOutputParser(pydantic_object=MySchema)
模型返回 Pydantic 对象（校验）	PydanticOutputParser(pydantic_object=MyModel)
模型返回结构化对象（推荐）	llm.with_structured_output(schema=MyModel)
两个步骤顺序执行	step1 | step2
多个步骤同时跑（并行）	{"a": chain_a, "b": chain_b} 或 RunnableParallel({...})
保留输入 + 加新字段	{"raw": RunnablePassthrough(), "new": lambda x: ...}
把 Python 函数放入链	RunnableLambda(my_func)
失败自动重试	llm.with_retry(stop_after_attempt=3)
主模型故障切备用	primary.with_fallbacks([backup])
运行时动态改参数	llm.configurable_fields(temperature=ConfigurableField(...))
多轮对话记忆	按 session_id 保存消息列表，调用时传给 MessagesPlaceholder(variable_name="history")
7.4 一个完整项目模板
把前面学的所有知识浓缩成一个可直接用的最小化模板：
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# 三行代码定义完整流水线
prompt = ChatPromptTemplate.from_template("将以下内容翻译为{target_lang}：\n{text}")
llm = ChatOpenAI(
    model=os.environ["OPENAI_MODEL"],
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
    base_url=os.getenv("OPENAI_BASE_URL") or None,
)
chain = prompt | llm | StrOutputParser()

# 一行代码调用
result = chain.invoke({"target_lang": "英文", "text": "人工智能是新一轮科技革命的核心驱动力。"})
print(result)
这个模板可以作为一个新项目的起点——把 prompt 的模板内容、model 参数、parser 类型替换成你需要的即可。

八、连接本地模型
8.1 安装 Ollama 与下载模型
本地调用链路为“Python 程序 → Ollama 服务 → 本机模型”。安装 langchain-ollama 只能准备 Python 集成，不能替代安装和启动 Ollama。
1. 从 Ollama 下载页 下载对应系统程序并安装。访问https://ollama.com/search可以查看Ollama支持的模型。使用命令行可以下载并运行模型，例如运行qwen2.5:0.5b模型：
ollama run qwen2.5:0.5b

2. 启动应用，新开终端执行 ollama --version。

3. 下载模型ollama run qwen2.5:0.5b，先在终端完成一次对话。
4. 
5. 
6. 终端调用正常后再接入 Python。
ollama run qwen2.5:0.5b
ollama list
ollama run qwen2.5:0.5b
8.2 使用 ChatOllama

uv add "langchain-ollama==1.1.0"
from langchain_ollama import ChatOllama

model = ChatOllama(
    model="qwen2.5:0.5b",
    base_url="http://localhost:11434",
)
reply = model.invoke(
    "什么是数组"
)
print(reply.text)

与在线示例相比，初始化类与配置改变，但仍通过 invoke 调用并读取消息文字。可用的模型标签以 ollama list 为准。
如果需要复用已下载模型，可在应用设置中调整模型位置，保留完整模型目录结构；重启后用 ollama list 检查是否识别。不要只复制一个任意名称的权重文件，就认为安装完成。
可以按以下步骤检查目录迁移：
1. 找到已经下载完成的模型目录，确认包含应用所需的完整文件结构。
2. 打开 Ollama 的设置，找到模型存储位置相关配置；名称可能显示为 Model location。
3. 将位置调整到目标模型目录，保存设置。
4. 重启应用，在终端执行 ollama list，确认所需标签出现。
5. 先运行 ollama run qwen2.5:0.5b，确认能回答，再执行 Python 示例。
设置界面随版本变化时，以该版本支持的模型目录配置方式为准。最终通过“能列出标签、能实际对话”判断迁移成功，不能只看路径文本已经改变。
8.3 本地调用排错
现象	先检查
连接被拒绝	应用是否启动、端口与地址是否一致
模型不存在	是否下载、标签是否与代码完全一致
终端正常但 Python 失败	集成包是否装入当前环境、base_url 是否正确
生成很慢	模型规模、内存、硬件及当前资源使用情况
localhost 表示运行 Python 的本机。若模型在另一台电脑，需要填写那台机器可访问的服务地址。
参考：Ollama 入门、Linux 安装。
代码调用
from langchain_ollama import ChatOllama

model = ChatOllama(
    model="qwen2.5:0.5b",
    base_url="http://localhost:11434",
)
reply = model.invoke(
    "什么是数组"
)
print(reply.text)
如果出现以下错误

需要安装  uv add langchain-ollama

然后执行刚才的代码文件，就会生效

参考资料
● LangChain 模型
● 消息
● Runnable 接口
● OpenAI Python SDK
● Google 模型集成
● Ollama 入门