import os
import re
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

app = FastAPI(title="University Library Assistant")
BOOKS = [
    ("Deep Learning", "يشرح بناء الشبكات العصبية وتدريبها.", ["الشبكات العصبية", "شبكات عصبية", "التعلم العميق", "neural networks", "deep learning"]),
    ("Computer Networking: A Top-Down Approach", "يشرح شبكات الحاسوب وبروتوكولات الإنترنت.", ["شبكات الحاسوب", "الشبكات الحاسوبية", "الانترنت", "networking", "tcp", "بروتوكولات"]),
    ("Database System Concepts", "يشرح قواعد البيانات العلائقية ولغة SQL.", ["قواعد البيانات", "قاعدة بيانات", "sql", "database"]),
]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=400)


def normalize(text):
    text = re.sub("[أإآ]", "ا", text.lower())
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/ask")
async def ask(body: Question):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "اكتب سؤالك أولاً.")
    query = normalize(question)
    sources = [
        {"id": i, "title": title, "description": description}
        for i, (title, description, tags) in enumerate(BOOKS, 1)
        if any(normalize(tag) in query for tag in [title, *tags])
    ]
    if not sources:
        return {"mode": "بحث في الفهرس", "answer": "ما لقيت تطابق بالفهرس التجريبي. جرّب اسم الموضوع بالعربي أو بالإنكليزي.", "sources": []}

    account = os.getenv("CF_ACCOUNT_ID")
    token = os.getenv("CF_API_TOKEN")
    local_answer = "وجدت بالفهرس كتب مرتبطة بموضوع سؤالك."
    mode = "بحث في الفهرس"
    if account and token:
        context = "\n".join(f"[{b['id']}] {b['title']} — {b['description']}" for b in sources)
        messages = [
            {"role": "system", "content": "أجب بالعربية اعتماداً على المراجع المرفقة فقط. اذكر رقم المصدر. إذا لم تكف المعلومات فقل ذلك. حالة الاستعارة غير معروفة."},
            {"role": "user", "content": f"المراجع:\n{context}\n\nالسؤال: {question}"},
        ]
        url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/@cf/meta/llama-3.3-70b-instruct-fp8-fast"
        try:
            async with httpx.AsyncClient(timeout=25) as client:
                response = await client.post(url, headers={"Authorization": f"Bearer {token}"}, json={"messages": messages, "max_tokens": 220})
            response.raise_for_status()
            answer = response.json()["result"]["response"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Empty model response")
            return {"mode": "جواب النموذج السحابي", "answer": answer, "sources": sources}
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            mode = "تعذّر اتصال النموذج · نتائج الفهرس"
    return {"mode": mode, "answer": local_answer, "sources": sources}
