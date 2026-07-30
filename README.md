# File Operations Agent

An AI-powered file operations agent built with LangGraph and Groq LLM that can perform file/folder operations (create, rename, move, delete) via natural language instructions — with user permission prompts before any destructive action.

## Features

- List directory contents
- Create, rename, move, and delete files and folders
- Bulk operations with a single permission prompt
- Permission gating before destructive operations
- Async-compatible permission callback support
- Safety guard against deletion of protected home directories

## Requirements

- Python 3.10+
- A [Groq API key](https://console.groq.com/)

## Installation

```bash
pip install langchain-core langchain-groq langgraph python-dotenv
```

## Configuration

Create a `.env` file in the project root:

```env
GROQ_API=<your_groq_api_key>
MODEL_NAME=llama-3.3-70b-versatile   # optional, this is the default
```

## Usage

### CLI

```bash
python FileOperations_Agent.py
```

You will be prompted for:
1. A target directory path (defaults to current directory)
2. A natural language instruction (e.g. `"Delete all .log files"`, `"Create a folder named reports"`)

### Programmatic

```python
from FileOperations_Agent import run_agent, set_permission_callback

# Optional: set a custom permission handler
set_permission_callback(lambda details: True)  # auto-approve

result = run_agent("/path/to/directory", "Rename file1.txt to file2.txt")
print(result)
```

## Tools

| Tool | Description |
|---|---|
| `list_directory` | Lists all files and folders at a given path |
| `perform_file_operation` | Performs a single create/rename/move/delete with permission prompt |
| `perform_bulk_operations` | Performs multiple operations at once with a single permission prompt |

## Safety

- Deletion of home directory and common user folders (Downloads, Documents, Desktop, etc.) is blocked.
- Every destructive operation requires explicit user approval before execution.
