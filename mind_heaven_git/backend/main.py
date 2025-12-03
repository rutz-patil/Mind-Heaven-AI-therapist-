# Step1: Setup FastAPI backend
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from ai_agent import graph, SYSTEM_PROMPT, parse_response

app = FastAPI()

# Step2: Receive and validate request from Frontend
class Query(BaseModel):
    message: str



@app.post("/ask")
async def ask(query: Query):
    inputs = {"messages": [("system", SYSTEM_PROMPT), ("user", query.message)]}
    #inputs = {"messages": [("user", query.message)]}
    stream = graph.stream(inputs, stream_mode="updates")
    print("final_response",stream)

    for chunk in stream:
        print("Chunk received:", chunk)  # optional debugging

    # Extract content from model > messages > [0] > content
    if "model" in chunk:
        messages = chunk["model"].get("messages", [])
        if messages and hasattr(messages[0], "content"):
            final_response = messages[0].content

    return final_response
    



    # Step3: Send response to the frontend


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)