"""LiteLLM の completion(response_format=...) で構造化出力を得る。

Pydantic モデルを response_format に渡すと、JSON Schema に従った出力が
保証される（プロバイダー側の Structured Outputs 機能を活用）。
"""

from litellm import completion
from pydantic import BaseModel, Field


class TaskExtraction(BaseModel):
    """ユーザーの自然文からタスクを抽出する。"""

    title: str = Field(..., description="タスクの短いタイトル")
    priority: str = Field(..., description="high / medium / low のいずれか")
    due_date: str | None = Field(None, description="期限。YYYY-MM-DD 形式、なければnull")
    tags: list[str] = Field(default_factory=list, description="関連するタグ")


user_input = "明日までに取引先に提案書を送る、優先度高め。タグは営業と提案書"

response = completion(
    model="openai/gpt-5.4",
    messages=[
        {"role": "system", "content": "ユーザー入力からタスク情報を抽出してください。"},
        {"role": "user", "content": user_input},
    ],
    response_format=TaskExtraction,
)

raw = response.choices[0].message.content
task = TaskExtraction.model_validate_json(raw)

print("=== 構造化されたタスク ===")
print(f"  title    : {task.title}")
print(f"  priority : {task.priority}")
print(f"  due_date : {task.due_date}")
print(f"  tags     : {task.tags}")
