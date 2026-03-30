from graph.state_schema import AgentState


def route_intent(state: AgentState) -> str:
    """generate or explain based on router_node """
    if state.get("intent") == "Generate":
        return "generate"
    return "explain"


def should_learn(state: AgentState) -> str:
    """Decide self-learning or skip it"""
    if (state.get("retrieval_mode") != "exact_match" and state.get("teach_data")):
        return "learn"
    return "skip"