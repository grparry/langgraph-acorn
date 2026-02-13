# LangGraph + AcornFlow Workflow Diagrams

## 1. Migration Orchestrator

The main workflow implementing graph backpropagation for codebase migration.

```mermaid
flowchart TD
    START([START]) --> init[Initialize<br/>Load dual-graph]

    init --> gen[Generate Stories<br/>Sort by gradient]
    gen --> review{Human<br/>Review}

    review -->|approved| exec[Execute Stories<br/>via CodeOrch]
    review -->|skip| recomp
    review -->|reject| blocked

    exec --> reingest[Reingest Code<br/>• Detect changes<br/>• Update graph<br/>• Recompute deltas]

    reingest --> recomp[Recompute State<br/>• Reload deltas<br/>• Calc loss<br/>• Find unblocked]

    recomp --> check{Converged?}
    check -->|loss > 0| gen
    check -->|loss ≈ 0| final
    check -->|plateaued| blocked

    blocked[Handle Blocked] -->|continue| gen
    blocked -->|abort| final

    final[Finalize<br/>Generate report] --> END([END])

    style review fill:#FFE4B5,stroke:#333
    style check fill:#FFE4B5,stroke:#333
    style reingest fill:#87CEEB,stroke:#333
```

---

## 2. Impact Analysis

Structured workflow for analyzing change impact.

```mermaid
flowchart TD
    START([START]) --> identify[Identify Target<br/>Search graph]

    identify --> direct[Find Direct Impacts<br/>Immediate callers/imports]

    direct --> trans[Find Transitive Impacts<br/>Deep dependency trace]

    trans --> entry[Find Affected Entry Points<br/>API endpoints impacted]

    entry --> risk[Assess Risk<br/>LOW/MEDIUM/HIGH/CRITICAL]

    risk --> summary[Generate Summary<br/>Markdown report]

    summary --> END([END])

    identify -.->|not found| error[Handle Error]
    error --> END

    style risk fill:#FFE4B5,stroke:#333
```

---

## 3. Entry Point Tracer

Traces API routes through to database persistence.

```mermaid
flowchart TD
    START([START]) --> resolve[Resolve Entry Point<br/>Find by route URL]

    resolve --> trace[Trace to Persistence<br/>Follow call chain]

    trace --> analyze[Analyze Operations<br/>Categorize reads/writes]

    analyze --> diagram[Generate Flow Diagram<br/>Mermaid output]

    diagram --> summary[Generate Summary<br/>• Services crossed<br/>• DB operations<br/>• Call depth]

    summary --> END([END])

    resolve -.->|not found| error[Handle Error]
    error --> END

    style trace fill:#87CEEB,stroke:#333
```

---

## 4. Code Investigation Agent

ReAct-style agent for exploring code.

```mermaid
flowchart TD
    START([START]) --> investigate[Investigation Node<br/>LLM reasoning]

    investigate --> tools{Tool Calls?}

    tools -->|yes| exec[Execute Tools<br/>• Graph queries<br/>• Code analysis<br/>• Search]

    exec --> process[Process Results<br/>Extract findings]

    process --> investigate

    tools -->|no| synth{Max<br/>Iterations?}

    synth -->|yes| synthesize[Synthesize Findings<br/>Final summary]
    synth -->|no| END([END])

    synthesize --> END

    style investigate fill:#DDA0DD,stroke:#333
    style exec fill:#87CEEB,stroke:#333
```

---

## Workflow Comparison

| Workflow | Type | Human-in-Loop | Checkpointed | Use Case |
|----------|------|---------------|--------------|----------|
| Migration Orchestrator | State Machine | ✅ Yes | ✅ Yes | Multi-week codebase migration |
| Impact Analysis | Linear Pipeline | ❌ No | ❌ No | Change risk assessment |
| Entry Point Tracer | Linear Pipeline | ❌ No | ❌ No | API route debugging |
| Code Investigation | ReAct Agent | ❌ No | ✅ Yes | Ad-hoc code questions |

---

## How to View

### Option 1: Markdown Preview
Open this file in VS Code, GitHub, or any Markdown viewer with Mermaid support.

### Option 2: Mermaid Live Editor
Copy any diagram to https://mermaid.live

### Option 3: Generate PNGs
```bash
cd /Users/Shared/GitHub/langgraph-acorn
pip install grandalf
python visualize.py --png
```

### Option 4: LangGraph Studio (Interactive)
```bash
pip install langgraph-studio
python visualize.py --serve --workflow migration
```
Open http://localhost:8123 in browser.
