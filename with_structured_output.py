"""ChatLiteLLM.with_structured_output() で Pydantic スキーマに変換する。

LangChain インターフェースを使う場合のスタンダードな書き方。
"""

import litellm
from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel, Field

litellm.modify_params = True


class CompanyInfo(BaseModel):
    """会社情報。"""

    name: str = Field(..., description="会社名")
    industry: str = Field(..., description="業界")
    founded_year: int | None = Field(None, description="設立年")
    headquarters: str = Field(..., description="本社所在地")
    public: bool = Field(..., description="上場しているかどうか")


llm = ChatLiteLLM(model="openai/gpt-5.5")
structured_llm = llm.with_structured_output(CompanyInfo)

text = """
クラスメソッド株式会社は2004年7月に設立された日本のIT企業で、
クラウドコンピューティング・データ分析を中心とする業界に属しています。
本社は東京都にあり、株式は非公開です。
"""

result: CompanyInfo = structured_llm.invoke(text)

print("=== 抽出結果 ===")
print(f"  name           : {result.name}")
print(f"  industry       : {result.industry}")
print(f"  founded_year   : {result.founded_year}")
print(f"  headquarters   : {result.headquarters}")
print(f"  public         : {result.public}")
