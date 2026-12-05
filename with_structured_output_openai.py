"""ChatLiteLLM.with_structured_output() を OpenAI Strict mode 対応で書く。

OpenAI の Structured Outputs (Strict mode) は「全フィールドを required に
含める」ことを強制するため、Optional 相当のフィールドも Field(None) ではなく
Field(...) を使って required 扱いにし、不明なら null を入れさせる設計に寄せる。
"""

import litellm
from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel, Field

litellm.modify_params = True


class CompanyInfo(BaseModel):
    """会社情報（OpenAI Strict mode 互換: 全フィールド required + nullable で表現）。"""

    name: str = Field(..., description="会社名")
    industry: str = Field(..., description="業界")
    # OpenAI Strict mode は Optional でも required に含める必要があるため、
    # Field(None) ではなく Field(...) で必須にし、不明なら null を返させる。
    founded_year: int | None = Field(..., description="設立年。不明なら null")
    headquarters: str = Field(..., description="本社所在地")
    public: bool = Field(..., description="上場しているかどうか")


llm = ChatLiteLLM(model="openai/gpt-5.5")
structured_llm = llm.with_structured_output(CompanyInfo)

# ケース1: 設立年が文中にある
text1 = """
クラスメソッド株式会社は2004年7月に設立された日本のIT企業で、
クラウドコンピューティング・データ分析を中心とする業界に属しています。
本社は東京都にあり、株式は非公開です。
"""

# ケース2: 設立年が文中に無い -> founded_year は null になるはず
text2 = """
スターアップ株式会社はAIを活用した業務支援サービスを提供する企業で、
本社は大阪市にあります。設立年は不明、株式は非公開です。
"""

for label, text in [("ケース1（設立年あり）", text1), ("ケース2（設立年なし）", text2)]:
    result: CompanyInfo = structured_llm.invoke(text)
    print(f"=== {label} ===")
    print(f"  name           : {result.name}")
    print(f"  industry       : {result.industry}")
    print(f"  founded_year   : {result.founded_year}")
    print(f"  headquarters   : {result.headquarters}")
    print(f"  public         : {result.public}")
    print()
