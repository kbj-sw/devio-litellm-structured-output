"""ネストした Pydantic モデルでより複雑な情報を抽出する。

会議の議事録から、参加者・アクション項目・決定事項を一括抽出する例。
"""

import litellm
from langchain_litellm import ChatLiteLLM
from pydantic import BaseModel, Field

litellm.modify_params = True


class Person(BaseModel):
    name: str
    role: str | None = None


class ActionItem(BaseModel):
    description: str = Field(..., description="やるべきこと")
    assignee: str = Field(..., description="担当者")
    due: str | None = Field(None, description="期限")


class Meeting(BaseModel):
    """議事録の構造化。"""

    title: str = Field(..., description="会議タイトル")
    date: str = Field(..., description="開催日")
    participants: list[Person] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list, description="決定事項")
    actions: list[ActionItem] = Field(default_factory=list)


minutes = """
2026年5月3日 週次定例
参加者: 田中（PM）、佐藤（エンジニア）、山田（デザイナー）

議題:
- 新機能リリースの最終確認 -> 5/15リリース確定
- バグ#234の対応 -> 佐藤が5/8までに修正
- ロゴ刷新 -> 山田が5/20までに案を3つ提示

その他:
- 来週の定例は山田休暇のため水曜開催に変更
"""

llm = ChatLiteLLM(model="anthropic/claude-sonnet-4-6").with_structured_output(Meeting)
meeting: Meeting = llm.invoke(f"以下の議事録を構造化してください:\n{minutes}")

print(f"=== {meeting.title} ({meeting.date}) ===")
print("\n参加者:")
for p in meeting.participants:
    print(f"  - {p.name} ({p.role or '-'})")
print("\n決定事項:")
for d in meeting.decisions:
    print(f"  - {d}")
print("\nアクション:")
for a in meeting.actions:
    print(f"  - [{a.assignee}] {a.description} (期限: {a.due or '未定'})")
