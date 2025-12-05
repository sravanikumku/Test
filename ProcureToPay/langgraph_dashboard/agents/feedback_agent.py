# from langgraph_dashboard import prompts
# from langgraph_dashboard.langgraph import P2PState
# from langchain_core.messages import AIMessage
# import llm_calling


# async def feedback_node(state: P2PState, user_input: str):
#     # LLM interprets user feedback

#     prompt = prompts.feedback_prompt.format(
#         user_input=user_input
#     )

#     llm = llm_calling.get_llm

#     response = llm.invoke([
#         {"role": "user", "content": prompt}
#     ])
#     intent = response.content.strip()
#     state.user_feedback = user_input
#     state.satisfied = intent.get("satisfied", False)
#     return {
#         "user_feedback": user_input,
#         "satisfied": intent.get("satisfied", False),
#         "messages": [
#             AIMessage(content=f"User Feedback Interpretation Output:\n{intent}")
#         ]
#     }


import asyncio
from httpx import HTTPStatusError
from langchain_core.messages import AIMessage
from langgraph_dashboard import prompts
# from langgraph_dashboard.langgraph import P2PState
import llm_calling

MAX_FEEDBACK_ATTEMPTS = 3        # max times user can give feedback

async def feedback_node(state, user_input: str):
    if state.feedback_count >= MAX_FEEDBACK_ATTEMPTS:
        state.messages.append("[SYSTEM] Maximum feedback attempts reached.")
        return {
            "user_feedback": user_input,
            "satisfied": state.satisfied,
            "messages": state.messages,
            "error": "Maximum feedback attempts reached"
        }

    prompt = prompts.feedback_prompt.format(user_input=user_input)
    llm = llm_calling.get_llm()

    attempt = 0
    while attempt < 3:
        try:
            response = llm.invoke([{"role": "user", "content": prompt}])
            intent_text = response.content.strip()
            first_line = intent_text.splitlines()[0]
            satisfied = "True" in first_line
            break
        except HTTPStatusError as e:
            if e.response.status_code == 429:   # Rate limit
                attempt += 1
                wait_time = 2 ** attempt        # exponential backoff
                await asyncio.sleep(wait_time)
            else:
                raise
        except Exception as e:
            state.messages.append(f"[ERROR] LLM call failed: {e}")
            intent_text = str(e)
            satisfied = False
            break

    state.feedback_count += 1
    state.user_feedback = user_input
    state.satisfied = satisfied
    # state.messages.append(f"User Feedback Interpretation Output:\n{intent_text}")

    return {
        "user_feedback": user_input,
        "satisfied": satisfied,
        "messages": [
            AIMessage(content=f"Anomalies Summary:\n{intent_text}")
        ]
    }

