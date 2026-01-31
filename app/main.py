from fastapi import FastAPI, HTTPException
from schemas.chatbot import ChatbotRequest, ChatbotResponse
from services.agent_service import agent
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

@app.get("/")
async def app_root():
    return {"message": "Hello from the main application!"}


@app.post("/chat", tags=["chatbot"], summary="Chatbot Endpoint", description="Endpoint for chatbot interactions.")
async def chatbot_endpoint(request: ChatbotRequest)-> ChatbotResponse:
    try:
        bot_response = agent.run(
            input=request.query,
            stream=False,
            response_mode="parsed",
            session_id=request.chat_id
        )
        return ChatbotResponse(
            response=bot_response.content
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")