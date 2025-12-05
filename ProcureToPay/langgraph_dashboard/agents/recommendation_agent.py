from langgraph_dashboard import prompts
# from langgraph_dashboard.langgraph import P2PState
import llm_calling
from langchain_core.messages import AIMessage


async def recommendation_node(state):
    # LLM + MCP together for recommendations
    root_cause = state.root_cause
    forecast = state.forecast
    anomalies = state.anomalies
    
    prompt = prompts.recommendation_prompt.format(
        root_cause=root_cause,
        forecast=forecast,
        anomalies=anomalies
    )

    llm = llm_calling.get_llm()

    response = await llm.ainvoke([
        {"role": "user", "content": prompt}
    ])

    final_recos = response.content.strip()

    return {
        "recommendations": final_recos,
        "messages": [
            AIMessage(content=f"Recommendations:\n{final_recos}")
        ]
    }