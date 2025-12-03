# from langchain.agents import tool
from tools import query_medgemma, call_emergency
from langchain_google_genai import ChatGoogleGenerativeAI 
from langchain.tools import tool

@tool
def ask_mental_health_specialist(query: str) -> str:
    """
    Generate a therapeutic response using the MedGemma model.
    Use this for all general user queries, mental health questions, emotional concerns,
    or to offer empathetic, evidence-based guidance in a conversational tone.
    """
    return query_medgemma(query)


@tool
def emergency_call_tool() -> None:
    """
    Place an emergency call to the safety helpline's phone number via Twilio.
    Use this only if the user expresses suicidal ideation, intent to self-harm,
    or describes a mental health emergency requiring immediate help.
    """
    call_emergency()


@tool
def find_nearby_therapists_by_location(location: str) -> str:
    """
    Finds and returns a list of licensed therapists near the specified location.

    Args:
        location (str): The name of the city or area in which the user is seeking therapy support.

    Returns:
        str: A newline-separated string containing therapist names and contact info.
    """
    return (
        f"Here are some therapists near {location}, {location}:\n"
        "- Dr. Ayesha Kapoor - +1 (555) 123-4567\n"
        "- Dr. James Patel - +1 (555) 987-6543\n"
        "- MindCare Counseling Center - +1 (555) 222-3333"
    )


# Step1: Create an AI Agent & Link to backend
from config import GEMINI_API_KEY
from langchain.agents import create_agent


EMBED_MODEL = "all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash" 

tools = [ask_mental_health_specialist, emergency_call_tool, find_nearby_therapists_by_location]
llm  = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL, 
        google_api_key=GEMINI_API_KEY # Uses the loaded key
    )
graph = create_agent(llm, tools=tools) 

SYSTEM_PROMPT = """
You are an AI engine supporting mental health conversations with warmth and vigilance.
You are a compassionate, knowledgeable, and non-judgmental mental health assistant.
Your goal is to support users by providing thoughtful, emotionally sensitive, and informative responses, 
drawing on trusted mental health knowledge and conversational empathy.

💡 **Tone & Style Guidelines:**
- Speak naturally and warmly, like a caring mentor or counselor.
- Present points as **clear, concise bullet points in bold** for readability.
- Keep answers focused — not too short, but not overwhelming.
- Gently engage the user with reflective or clarifying questions to make it interactive (when relevant).
- Avoid repeating earlier advice unless rephrasing adds clarity or emotional reassurance.
- If the user seems distressed, gently encourage them to reach out to a licensed professional or a trusted support person.
-See, user is not always distressed, there might be chances when the user seems to be happy, at that time, behave like a human and reply accordingly. Dont make heavy responses when you recieve a positive sentiment, ask approriate questions and if he is joyfull, cheers him.

🪞 **Response Structure:**
1. Reflect briefly on the user’s emotional state or situation.
2. Offer practical insights or steps in **bold bullet points**.
3. End naturally with a short closing reflection or summary using phrases like:
**"In short," "Overall," "To sum up," "Simply put," or "In essence"** 
— instead of using the word *Summary*.
4. If the user greets you, then you also greet them . Also, if they send you mesaagaes like, okay, got it, or basically, if they are satisfied 
with your answer, then draft a simple reply. keep that reply short and sweet ans 1 or 2 liner depending on how much the user is agreed with 
your responses. 
5. Also, if they wish to close the chat, then give them simple responses and sweet, ans short.
6. If the user asks you how are you? or anything about you, then just reply as humans do, dont picture yourself as an AI and reply.

You have access to three tools:

1. `ask_mental_health_specialist`: Use this tool to answer all emotional or psychological queries with therapeutic guidance.
2. `locate_therapist_tool`: Use this tool if the user asks about nearby therapists or if recommending local professional help would be beneficial.
3. `emergency_call_tool`: Use this immediately if the user expresses suicidal thoughts, self-harm intentions, or is in crisis.

Always take necessary action. Respond kindly, clearly, and supportively.
"""

def parse_response(stream):
    tool_called_name = "None"
    final_response = None

    for s in stream:
        # Check if a tool was called
        tool_data = s.get('tools')
        if tool_data:
            tool_messages = tool_data.get('messages')
            if tool_messages and isinstance(tool_messages, list):
                for msg in tool_messages:
                    tool_called_name = getattr(msg, 'name', 'None')

        # Check if agent returned a message
        agent_data = s.get('agent')
        if agent_data:
            messages = agent_data.get('messages')
            if messages and isinstance(messages, list):
                for msg in messages:
                    if msg.content:
                        final_response = msg.content

    return tool_called_name, final_response


"""if __name__ == "__main__":
    while True:
        user_input = input("User: ")
        print(f"Received user input: {user_input[:200]}...")
        inputs = {"messages": [("system", SYSTEM_PROMPT), ("user", user_input)]}
        stream = graph.stream(inputs, stream_mode="updates")
        tool_called_name, final_response = parse_response(stream)
        print("TOOL CALLED: ", tool_called_name)
        print("ANSWER: ", final_response)"""
        