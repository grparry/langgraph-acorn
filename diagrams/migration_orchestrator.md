# Migration Orchestrator Workflow

## Full Flow Diagram

```mermaid
flowchart TD
    subgraph "Initialization"
        START([START]) --> init[Initialize]
        init -->|Load dual-graph| gen
    end

    subgraph "Story Generation Loop"
        gen[Generate Stories<br/>from gradients] --> review{Human Review}
        review -->|approved| exec[Execute Stories]
        review -->|skip| recomp
        review -->|reject| blocked
    end

    subgraph "Code Update Pipeline"
        exec --> reingest[Reingest Code]
        reingest -->|detect changes| reingest
        reingest -->|apply updates| reingest
        reingest -->|resolve graph| recomp
    end

    subgraph "Convergence Check"
        recomp[Recompute State] --> check{Check<br/>Convergence}
        check -->|loss > 0| gen
        check -->|converged| final
        check -->|blocked| blocked
    end

    subgraph "Terminal States"
        blocked[Handle Blocked] -->|continue| gen
        blocked -->|abort| final
        final[Finalize] --> END([END])
    end

    style START fill:#90EE90
    style END fill:#FFB6C1
    style review fill:#FFE4B5
    style check fill:#FFE4B5
    style reingest fill:#87CEEB
    style recomp fill:#87CEEB
```

## Phase Details

### 1. INITIALIZE
- Load MIGRATION_DELTA nodes from graph
- Load target COMPONENT nodes
- Compute reverse topological order
- Calculate initial loss function

### 2. GENERATE_STORIES
- Find unblocked deltas (dependencies met)
- Sort by gradient × business_weight
- Generate stories for top N deltas

### 3. HUMAN_REVIEW ⏸️
- **Interrupt point** - workflow pauses here
- Shows generated stories for approval
- Resume with: `approved`, `skip`, `abort`

### 4. EXECUTE_STORIES
- Create stories in CodeOrch
- Execute via ProfileBasedStoryExecutor
- Update delta states on completion
- Propagate constraints to dependents

### 5. REINGEST_CODE 🔄
- Detect file changes (SHA-256)
- Analyze impact on graph
- Apply incremental update
- Trigger graph resolution
- Recompute delta distances

### 6. RECOMPUTE
- Reload all deltas
- Recalculate loss function
- Find newly unblocked deltas
- Track loss history

### 7. CHECK_CONVERGENCE
- Loss < 0.01 → complete
- All nodes modernized → complete
- Loss plateaued → blocked
- Otherwise → continue loop

## State Transitions

```
MIGRATION_DELTA states:
legacy → analyzed → adaptered → in_flight → modernized → verified
                  ↘ partially_superseded ↗
                  ↘ fully_superseded (terminal, loss=0)
```

## Loss Function

```
Loss = Σ (distance_i × weight_i × active_lines_i)
       for all MIGRATION_DELTA nodes not in terminal state

Gradient = 1 - distance (higher = more complete)
Priority = gradient × business_weight
```
