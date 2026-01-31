from pydantic import BaseModel

class ChatbotRequest(BaseModel):
    query: str
    chat_id: str

class ChatbotResponse(BaseModel):
    response: str