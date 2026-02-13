# LangGraph + AcornFlow Integration

LangGraph workflows for leveraging the AcornFlow code graph in migration and code analysis pipelines.

## Workflows

- **Migration Orchestrator** - Graph backpropagation for codebase migration
- **Impact Analysis** - Change impact analysis
- **Entry Point Tracer** - API route to database tracing
- **Code Investigation** - ReAct agent for code exploration

## Quick Start

```bash
# Create virtual environment with Python 3.11+
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .

# Start LangGraph Studio
langgraph dev
```

## Usage

```bash
# Start a migration
python run_migration.py start --legacy 156,157 --target 59 --name fi-admin-service

# Resume after review
python run_migration.py resume --thread migration-1 --approval approved
```
