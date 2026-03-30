from langgraph.graph import StateGraph, END
from graph.state_schema import AgentState
from graph.nodes import router_node,explain_node,retrieve_node,generate_node,self_learn_node,respond_node
from graph.routing import route_intent, should_learn


def build_graph(llm, humaneval_db, learned_db, memory):
    """ build and compile the langgraph pipeline"""

    graph = StateGraph(AgentState)

    graph.add_node("router", lambda state: router_node(state, llm))
    graph.add_node("explain", lambda state: explain_node(state, llm, memory))
    graph.add_node("retrieve",lambda state: retrieve_node(state, learned_db, humaneval_db))
    graph.add_node("generate", lambda state: generate_node(state, llm, memory))
    graph.add_node("self_learn",lambda state: self_learn_node(state, learned_db, memory))
    graph.add_node("respond", respond_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_intent,
        {
            "generate": "retrieve", 
            "explain": "explain",
        }
    )

    graph.add_edge("explain", "respond")
    graph.add_edge("retrieve", "generate")

    graph.add_conditional_edges(
        "generate",
        should_learn,
        {
            "learn": "self_learn",
            "skip": "respond",
        }
    )

    graph.add_edge("self_learn", "respond")
    graph.add_edge("respond", END)

    return graph.compile()