import os
import json
import asyncio
import shutil
import warnings
from pathlib import Path
from dotenv import load_dotenv
from typing import Callable, Optional

warnings.filterwarnings("ignore", category=DeprecationWarning)
load_dotenv()

from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent

_permission_callback: Optional[Callable] = None
_main_event_loop = None

def set_permission_callback(callback: Callable, loop=None):
    global _permission_callback, _main_event_loop
    _permission_callback = callback
    _main_event_loop = loop

def _ask_permission(details: dict) -> bool:
    if _permission_callback is not None:
        cb = _permission_callback
        if asyncio.iscoroutinefunction(cb):
            import concurrent.futures
            future = asyncio.run_coroutine_threadsafe(cb(details), _main_event_loop)
            try:
                return future.result(timeout=120)
            except concurrent.futures.TimeoutError:
                print(f"   -> [FileOp Agent] Permission request timed out after 120 seconds.")
                return False
        return cb(details)
    # Terminal fallback
    print("\n" + "=" * 50)
    print(f"  🔒 PERMISSION: {details['operation']} on {details['target_path']}")
    if details.get("destination"):
        print(f"  Details: {details['destination']}")
    print("=" * 50)
    return input("Allow? (y/n): ").strip().lower() == 'y'

@tool
def list_directory(target_path: str) -> str:
    """Lists all files and folders inside the given target path."""
    path = Path(target_path).resolve()
    if not path.exists() or not path.is_dir():
        return f"Error: Path does not exist or is not a directory: {target_path}"
    try:
        return json.dumps([item.name for item in path.iterdir()])
    except Exception as e:
        return f"Error listing directory: {str(e)}"

@tool
def perform_bulk_operations(operations: list[dict]) -> str:
    """Performs multiple file operations at once.
    Pass a list of dictionaries, where each dict MUST contain:
    - 'target_path': str (absolute path)
    - 'operation': 'create', 'rename', 'move', or 'delete'
    - 'destination': str (optional, new name or target dir)
    - 'content': str (optional, text content for create)
    - 'item_type': 'file' or 'folder' (optional)
    
    This tool asks the user for permission ONCE for the entire batch. Use this for ALL bulk operations (e.g. deleting multiple files).
    """
    if not operations:
        return "Error: No operations provided."
        
    op_types = list(set(op.get("operation", "unknown").upper() for op in operations))
    allowed = _ask_permission({
        "operation": f"BULK {', '.join(op_types)}",
        "target_path": "Multiple Files",
        "destination": f"{len(operations)} items will be affected"
    })
    
    if not allowed:
        return "PERMISSION DENIED: User rejected the bulk operation."
        
    import concurrent.futures
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = []
        for op in operations:
            futures.append(executor.submit(
                _core_file_operation,
                op.get("target_path", ""),
                op.get("operation", ""),
                op.get("destination", ""),
                op.get("content", ""),
                op.get("item_type", "auto")
            ))
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    return "\n".join(results)


@tool
def perform_file_operation(target_path: str, operation: str, destination: str = "", content: str = "", item_type: str = "auto") -> str:
    """Performs a SINGLE file/folder operation. 
    target_path: EXACT absolute path to the specific file or folder being operated on (e.g. /path/to/1.txt, NOT just the parent directory).
    operation: 'create', 'rename', 'move', or 'delete'
    destination: new name for rename, target dir for move, or name for create
    content: text content when creating a file
    item_type: 'file', 'folder', or 'auto' (inferred from extension)
    """
    path = Path(target_path).resolve()
    op = operation.lower().strip()

    if op in ["create", "delete", "rename"]:
        allowed = _ask_permission({
            "operation": op.upper(),
            "target_path": str(path),
            "destination": destination if op in ["rename", "create"] else ""
        })
        if not allowed:
            return f"PERMISSION DENIED: User rejected the {op} operation on {path}."

    return _core_file_operation(target_path, operation, destination, content, item_type)

def _core_file_operation(target_path: str, operation: str, destination: str = "", content: str = "", item_type: str = "auto") -> str:
    path = Path(target_path).resolve()
    op = operation.lower().strip()

    # Case-insensitive path resolution
    if not path.exists() and path.parent.exists():
        for child in path.parent.iterdir():
            if child.name.lower() == path.name.lower():
                path = child.resolve()
                break

    # Safety guard on protected dirs
    home_dir = Path.home().resolve()
    protected = [home_dir / d for d in ["", "Downloads", "Documents", "Desktop", "Pictures", "Videos", "Music"]]
    if op == "delete" and path in protected:
        return f"SAFETY ERROR: Deletion of '{path}' is blocked."

    try:
        if op == "create":
            target_creation = path / destination if destination else path
            make_file = (item_type == "file") or (item_type == "auto" and target_creation.suffix != "")
            if make_file:
                target_creation.parent.mkdir(parents=True, exist_ok=True)
                target_creation.write_text(content, encoding="utf-8")
                return f"ACTION_PERFORMED: Created file -> {target_creation}"
            else:
                target_creation.mkdir(parents=True, exist_ok=True)
                return f"ACTION_PERFORMED: Created directory -> {target_creation}"

        if not path.exists():
            return f"Error: Path does not exist: {target_path}"

        if op == "delete":
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)
            return f"ACTION_PERFORMED: Deleted -> {path}"

        elif op == "rename":
            if not destination:
                return "Error: Destination name required for rename."
            new_path = path.parent / destination
            path.rename(new_path)
            return f"ACTION_PERFORMED: Renamed '{path.name}' to '{destination}'"

        elif op == "move":
            if not destination:
                return "Error: Destination folder required for move."
            dest_dir = Path(destination)
            dest_dir.mkdir(parents=True, exist_ok=True)
            path.rename(dest_dir / path.name)
            return f"ACTION_PERFORMED: Moved '{path.name}' to '{dest_dir}'"

        else:
            return f"Error: Unknown operation '{op}'. Allowed: create, rename, move, delete."

    except Exception as e:
        return f"Error executing operation: {str(e)}"

def run_agent(target_path: str, user_prompt: str) -> str:
    api_key = os.getenv("GROQ_API")
    model_name = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")
    if not api_key:
        return "Error: API key missing in .env"

    llm = ChatGroq(api_key=api_key, model=model_name, temperature=0)
    tools = [list_directory, perform_bulk_operations, perform_file_operation]

    system_prompt = f"""You are a precise File Operations Agent.
    Base Target Path: "{target_path}"
    User Instruction: "{user_prompt}"

    STRICT WORKFLOW RULES:
    1. FIRST call `list_directory` on "{target_path}" to see existing items.
    2. If the instruction involves deleting or modifying MULTIPLE items (bulk):
       - Call `perform_bulk_operations` ONCE with the list of all operations. This automatically asks for user permission once.
       - NEVER call `perform_file_operation` in a loop for multiple files.
    3. For a SINGLE item operation, use `perform_file_operation` which handles permission itself. Ensure `target_path` is the EXACT absolute path to the specific file or folder being operated on (e.g., '{target_path}/1.txt', NOT just '{target_path}').
    4. When creating files (e.g. .txt), pass item_type='file'. For folders pass item_type='folder'.
    5. After all operations complete, respond with a short success summary.
    """

    agent_executor = create_react_agent(llm, tools)
    events = agent_executor.stream(
        {"messages": [("system", system_prompt), ("user", f"Base Path: {target_path}\nInstruction: {user_prompt}")]},
        stream_mode="updates"
    )

    final_output = ""
    for event in events:
        if "agent" in event:
            agent_msg = event["agent"]["messages"][0]
            if agent_msg.tool_calls:
                for tc in agent_msg.tool_calls:
                    print(f"   -> [FileOp Agent] Tool Call: `{tc['name']}` with {tc['args']}")
            else:
                final_output = agent_msg.content
        elif "tools" in event:
            for tool_msg in event["tools"]["messages"]:
                print(f"   -> [FileOp Agent] Result: {tool_msg.content}")

    return final_output if final_output else "Operations completed successfully."

if __name__ == "__main__":
    path_input = input("Enter Path (default current directory): ").strip()
    target = path_input if path_input else os.getcwd()
    prompt_input = input("Enter Action Instruction: ").strip()
    instruction = prompt_input if prompt_input else "Perform file operation"
    print(run_agent(target, instruction))
