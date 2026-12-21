# LangChain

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



