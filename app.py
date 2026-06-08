import os
import uuid
import json
import re
import time
from typing import TypedDict, List, Dict, Any, Union, Literal
import chainlit as cl
from langchain_community.utilities import SQLDatabase
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.tools import Tool
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

# 1. Initialize local DB connections
pg_db = SQLDatabase.from_uri("postgresql://postgres:postgres@localhost:5432/agentaidb")
embeddings = OllamaEmbeddings(model="embeddinggemma:latest")
vector_store = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

# 2. Define the Agent Tools
def run_sql_query(query: str) -> str:
    """Executes a SQL query against the PostgreSQL database containing CSV/Excel data."""
    try:
        return pg_db.run(query)
    except Exception as e:
        return f"Error executing query: {str(e)}"

def search_unstructured_docs(query: str) -> str:
    """Searches PDFs, Markdown, and Docx files in Chroma DB for semantic matches."""
    docs = vector_store.similarity_search(query, k=3)
    return "\n\n".join([doc.page_content for doc in docs])

tools = [
    Tool(
        name="SQL_Query_Tool",
        func=run_sql_query,
        description="Useful for answering questions about structured numbers, CSVs, metrics, and Excel data. Input must be a valid SQL query."
    ),
    Tool(
        name="Document_Search_Tool",
        func=search_unstructured_docs,
        description="Useful for answering questions about policies, text PDFs, MD files, and guidelines using semantic search."
    )
]

# 3. Define the State Schema
class AgentState(TypedDict):
    input: str
    chat_history: List[tuple]
    plan: List[str]
    analysis_results: List[str]
    analyser_output: str
    critique: str
    critique_passed: bool
    retry_count: int
    final_output: str

# 4. Define Agent Nodes

async def planner_node(state: AgentState) -> Dict[str, Any]:
    user_input = state["input"]
    t0 = time.time()

    async with cl.Step(name="🗂️ Planning", type="run", default_open=False) as step_ui:
        step_ui.output = "Analyzing request…"
        await step_ui.update()

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the Planner Agent. Analyze the user's query and break it down into a step-by-step logical search and analysis plan.
You have access to: SQL_Query_Tool (for stock prices database) and Document_Search_Tool (for documentation/guidelines).
Create a numbered list of steps (max 5). Output steps only — no preamble or postamble.
"""),
            ("human", f"User request: {user_input}")
        ])

        llm = ChatOllama(model="llama3.2:latest", temperature=0)
        chain = prompt | llm
        response = await chain.ainvoke({})
        content = response.content

        steps = []
        for line in content.split("\n"):
            line_str = line.strip()
            if not line_str:
                continue
            match = re.match(r"^(\d+[\.\)-]|\-|\*)\s*(.*)", line_str)
            if match:
                step_text = match.group(2).strip()
                if step_text:
                    steps.append(step_text)
            elif len(line_str) > 5 and not line_str.lower().startswith("here") and not line_str.lower().startswith("sure"):
                steps.append(line_str)

        if not steps:
            steps = [f"Directly analyze: {user_input}"]

        elapsed = int(time.time() - t0)
        plan_desc = "\n".join([f"{i+1}. {s}" for i, s in enumerate(steps)])
        step_ui.name = f"🗂️ Planning  ·  {elapsed}s"
        step_ui.output = plan_desc
        await step_ui.update()

    return {"plan": steps}


async def analyser_node(state: AgentState) -> Dict[str, Any]:
    user_input = state["input"]
    plan = state["plan"]
    retry_count = state.get("retry_count", 0)
    critique = state.get("critique", "")
    t0 = time.time()

    async with cl.Step(
        name="🔍 Analysis",
        type="run",
        default_open=True
    ) as parent_step:

        if retry_count > 0:
            parent_step.output = f"Revising · attempt {retry_count}…"
        else:
            parent_step.output = "Executing plan…"
        await parent_step.update()

        llm = ChatOllama(model="llama3.2:latest", temperature=0)
        analysis_results = []

        for idx, step in enumerate(plan):
            # Compact label like "Ran SQL_Query_Tool >"
            async with cl.Step(
                name=f"Step {idx+1} · {step[:55]}{'…' if len(step) > 55 else ''}",
                type="run",
                default_open=False
            ) as sub_step:
                sub_step.output = "Selecting tool…"
                await sub_step.update()

                tool_prompt = ChatPromptTemplate.from_messages([
                    ("system", """You are the Analyser Agent. Decide which tool is required to complete the current step.
Tools available:
1. SQL_Query_Tool: PostgreSQL table 'stock_prices' with DATE column and ticker columns (e.g. "TCS", "AAPL"). Always double-quote column names.
2. Document_Search_Tool: Semantic search over PDFs/docs/markdown.
3. NONE: Answer directly without any tool.

Output EXACTLY this format:
TOOL: [SQL_Query_Tool | Document_Search_Tool | NONE]
QUERY: [your SQL or search query, or empty if NONE]
THOUGHT: [brief reasoning]"""),
                    ("human", f"""User Request: {user_input}
Current Step: {step}
Previous Findings: {analysis_results}
Challenger Critique (if any): {critique}

Provide your tool choice and query.""")
                ])

                tool_chain = tool_prompt | llm
                tool_resp = await tool_chain.ainvoke({})
                tool_content = tool_resp.content

                tool_name = "NONE"
                query_val = ""
                thought_val = ""

                for line in tool_content.split("\n"):
                    line_str = line.strip()
                    if line_str.upper().startswith("TOOL:"):
                        tool_name = line_str[5:].strip()
                    elif line_str.upper().startswith("QUERY:"):
                        query_val = line_str[6:].strip()
                    elif line_str.upper().startswith("THOUGHT:"):
                        thought_val = line_str[8:].strip()

                if query_val.startswith("`") and query_val.endswith("`"):
                    query_val = query_val.strip("`")

                result_text = ""
                if tool_name == "SQL_Query_Tool" and query_val:
                    sub_step.name = f"Ran SQL_Query_Tool · step {idx+1}"
                    sub_step.output = f"**Query:**\n```sql\n{query_val}\n```\nRunning…"
                    await sub_step.update()
                    try:
                        res = run_sql_query(query_val)
                        result_text = str(res)
                    except Exception as e:
                        result_text = f"Error: {str(e)}"

                elif tool_name == "Document_Search_Tool" and query_val:
                    sub_step.name = f"Searched documents · step {idx+1}"
                    sub_step.output = f"**Query:** `{query_val}`\nSearching…"
                    await sub_step.update()
                    try:
                        res = search_unstructured_docs(query_val)
                        result_text = str(res)
                    except Exception as e:
                        result_text = f"Error: {str(e)}"

                else:
                    sub_step.name = f"Reasoned directly · step {idx+1}"
                    sub_step.output = f"**Thought:** {thought_val}"
                    await sub_step.update()
                    result_text = "No tool needed."

                # Interpret result
                interpret_prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are the Analyser Agent. Summarize what you learned from the tool result. Be brief and factual."),
                    ("human", f"""Step: {step}
Tool: {tool_name}
Query: {query_val}
Raw Result: {result_text}

Provide a concise summary of the facts obtained.""")
                ])
                interpret_chain = interpret_prompt | llm
                interpret_resp = await interpret_chain.ainvoke({})
                step_summary = interpret_resp.content

                if tool_name == "SQL_Query_Tool" and query_val:
                    sub_step.output = f"**Query:**\n```sql\n{query_val}\n```\n\n**Result:** {step_summary}"
                elif tool_name == "Document_Search_Tool" and query_val:
                    sub_step.output = f"**Query:** `{query_val}`\n\n**Result:** {step_summary}"
                else:
                    sub_step.output = f"**Thought:** {thought_val}\n\n**Result:** {step_summary}"
                await sub_step.update()

                analysis_results.append(f"Step {idx+1}: {step}\nResult: {step_summary}")

        plan_results_str = "\n\n".join(analysis_results)

        consolidate_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are the Analyser Agent. Consolidate all step findings into a cohesive, structured answer."),
            ("human", f"""User Query: {user_input}
Plan & Step Results:
{plan_results_str}

Challenger Feedback: {critique}

Provide your consolidated findings.""")
        ])
        consolidate_chain = consolidate_prompt | llm
        consolidate_resp = await consolidate_chain.ainvoke({})
        analyser_output = consolidate_resp.content

        elapsed = int(time.time() - t0)
        parent_step.name = f"🔍 Analysis  ·  {elapsed}s"
        parent_step.output = analyser_output
        await parent_step.update()

    return {"analysis_results": analysis_results, "analyser_output": analyser_output}


async def challenger_node(state: AgentState) -> Dict[str, Any]:
    user_input = state["input"]
    plan = state["plan"]
    analyser_output = state["analyser_output"]
    retry_count = state.get("retry_count", 0)
    t0 = time.time()

    async with cl.Step(name="✅ Verification", type="run", default_open=False) as step_ui:
        step_ui.output = "Critically reviewing findings…"
        await step_ui.update()

        llm = ChatOllama(model="llama3.2:latest", temperature=0)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the Challenger Agent. Critically evaluate the Analyser's findings.
Verify:
1. Did the Analyser answer the core question?
2. Are there errors, logic flaws, or incorrect SQL?
3. Are numbers consistent and logical?

Output EXACTLY this format:
VALIDATION: [PASSED | FAILED]
CRITIQUE: [If FAILED, explain what is wrong. If PASSED, confirm why it is sound.]"""),
            ("human", f"""User Query: {user_input}
Plan: {plan}
Analyser's Findings: {analyser_output}

Evaluate the findings.""")
        ])

        chain = prompt | llm
        response = await chain.ainvoke({})
        content = response.content

        validation_status = "FAILED"
        critique_text = ""

        for line in content.split("\n"):
            line_str = line.strip()
            line_upper = line_str.upper()
            if "VALIDATION:" in line_upper:
                idx = line_upper.find("VALIDATION:")
                validation_status = line_str[idx + len("VALIDATION:"):].strip().upper()
            elif "CRITIQUE:" in line_upper:
                idx = line_upper.find("CRITIQUE:")
                critique_text = line_str[idx + len("CRITIQUE:"):].strip()

        if not critique_text:
            critique_text = content

        critique_passed = "PASSED" in validation_status or ("PASSED" in content.upper() and "FAILED" not in content.upper())

        elapsed = int(time.time() - t0)
        if critique_passed:
            step_ui.name = f"✅ Verified  ·  {elapsed}s"
            step_ui.output = critique_text
        else:
            step_ui.name = f"⚠️ Needs Revision  ·  attempt {retry_count + 1}"
            step_ui.output = critique_text
        await step_ui.update()

    return {
        "critique": critique_text,
        "critique_passed": critique_passed,
        "retry_count": retry_count + 1 if not critique_passed else retry_count
    }


async def narrator_node(state: AgentState) -> Dict[str, Any]:
    user_input = state["input"]
    analyser_output = state["analyser_output"]
    chat_history = state.get("chat_history", [])
    t0 = time.time()

    async with cl.Step(name="✍️ Generating report…", type="run", default_open=False) as step_ui:
        step_ui.output = "Formulating final narrative…"
        await step_ui.update()

        llm = ChatOllama(model="llama3.2:latest", temperature=0)

        prompt = ChatPromptTemplate.from_messages([
            ("system", """You are the Narrator Agent. Format the final analysis into a professional, engaging markdown report.
Use the facts provided. Do NOT invent new data.
Use clear headings, bullet points, and clean formatting.
Do not mention internal agents or critique loops. Write as a direct, professional analyst."""),
            ("human", f"""User Query: {user_input}
Validated Findings: {analyser_output}

Create the final markdown report.""")
        ])

        chain = prompt | llm
        response = await chain.ainvoke({})
        final_output = response.content

        elapsed = int(time.time() - t0)
        step_ui.name = f"✍️ Report compiled  ·  {elapsed}s"
        step_ui.output = "Done"
        await step_ui.update()

    updated_history = chat_history + [("human", user_input), ("ai", final_output)]
    return {"final_output": final_output, "chat_history": updated_history}


# 5. Define LangGraph Workflow

workflow = StateGraph(AgentState)

workflow.add_node("planner_node", planner_node)
workflow.add_node("analyser_node", analyser_node)
workflow.add_node("challenger_node", challenger_node)
workflow.add_node("narrator_node", narrator_node)

workflow.add_edge(START, "planner_node")
workflow.add_edge("planner_node", "analyser_node")
workflow.add_edge("analyser_node", "challenger_node")


def check_critique(state: AgentState) -> Literal["narrator_node", "analyser_node"]:
    if state.get("critique_passed", False) or state.get("retry_count", 0) >= 3:
        return "narrator_node"
    else:
        return "analyser_node"


workflow.add_conditional_edges(
    "challenger_node",
    check_critique,
    {
        "narrator_node": "narrator_node",
        "analyser_node": "analyser_node"
    }
)

workflow.add_edge("narrator_node", END)

memory = MemorySaver()
graph = workflow.compile(checkpointer=memory)


# 6. Chainlit Lifecycle Handlers

@cl.on_chat_start
async def setup_agent():
    thread_id = str(uuid.uuid4())
    cl.user_session.set("thread_id", thread_id)
    cl.user_session.set("chat_history", [])


@cl.on_message
async def handle_message(message: cl.Message):
    thread_id = cl.user_session.get("thread_id")
    chat_history = cl.user_session.get("chat_history", [])

    config = {"configurable": {"thread_id": thread_id}}

    # Run the multi-agent graph
    result = await graph.ainvoke(
        {
            "input": message.content,
            "chat_history": chat_history,
            "retry_count": 0,
            "analysis_results": [],
            "analyser_output": "",
            "critique": "",
            "critique_passed": False
        },
        config
    )

    cl.user_session.set("chat_history", result.get("chat_history", []))

    # Stream the final answer token-by-token
    final_output = result.get("final_output", "")
    msg = cl.Message(content="")
    await msg.send()

    # Simulate streaming by yielding word chunks
    words = final_output.split(" ")
    buffer = []
    for i, word in enumerate(words):
        buffer.append(word)
        # Flush every 4 words or at end
        if len(buffer) >= 4 or i == len(words) - 1:
            chunk = " ".join(buffer) + (" " if i < len(words) - 1 else "")
            await msg.stream_token(chunk)
            buffer = []

    await msg.update()