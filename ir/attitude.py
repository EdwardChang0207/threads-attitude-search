"""態度的四個類別與判斷準則(提案:admiring / sarcastic / critical / objective)。

同一份準則給三個地方用:人工標註頁面的說明、LLM zero-shot 的提示、介面上的名稱,
這樣人和模型是照同一套定義在判斷。
"""

LABELS = ("admiring", "sarcastic", "critical", "objective")
ZH = {"admiring": "讚賞", "sarcastic": "諷刺", "critical": "批評", "objective": "客觀"}
EN = {"admiring": "Admiring", "sarcastic": "Sarcastic", "critical": "Critical", "objective": "Objective"}

# 判斷的對象是「作者對貼文談論的人、事、物的態度」
GUIDE = {
    "admiring": {
        "zh": "表達喜歡、支持、稱讚、感謝或期待。",
        "en": "Expresses liking, support, praise, gratitude or anticipation.",
    },
    "sarcastic": {
        "zh": "用反話、挖苦、嘲弄來表達不滿;字面是稱讚或中性,實際是在酸。",
        "en": "Uses irony, mockery or ridicule; the wording looks positive or neutral but the intent is negative.",
    },
    "critical": {
        "zh": "直接表達不滿、抱怨、反對、指責或失望。",
        "en": "Directly expresses dissatisfaction, complaint, opposition, blame or disappointment.",
    },
    "objective": {
        "zh": "陳述事實、分享資訊、提問、徵求或閒聊,沒有明顯的褒貶。",
        "en": "States facts, shares information, asks, requests or chats, with no clear praise or blame.",
    },
}

# 拿不定時的判斷規則(人工標註與模型共用)
RULES = {
    "zh": [
        "判斷的是作者對貼文「主要談論對象」的態度,不是貼文裡提到的每一個人。",
        "同時有褒有貶時,看作者主要想表達哪一個:為了聲援甲而順帶罵乙,算讚賞;整篇主要在罵乙,算批評。",
        "諷刺只用在明顯說反話或挖苦的貼文;直接罵、直接抱怨是批評。",
        "廣告、徵求、提問、活動資訊、日常閒聊,沒有褒貶就是客觀。",
    ],
    "en": [
        "Judge the author's attitude toward the main subject of the post, not toward every person it mentions.",
        "When a post mixes praise and blame, go by what the author mainly wants to say: attacking B in passing while "
        "backing A is admiring; a post that is mainly an attack on B is critical.",
        "Use sarcastic only for clear irony or mockery; plain complaints and attacks are critical.",
        "Ads, requests, questions, event information and small talk with no praise or blame are objective.",
    ],
}
