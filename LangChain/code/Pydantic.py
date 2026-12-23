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