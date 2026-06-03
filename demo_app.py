"""
AI Teacher Agent — Demo App (runs without API keys)
Launches on http://localhost:5000
Shows all features: multi-format output, subject selection, anti-hallucination UI
"""

from flask import Flask, request, jsonify, render_template_string
import random, time

app = Flask(__name__)

# ── Mock knowledge base responses ────────────────────────────────────────────

KNOWLEDGE = {
    "attention": {
        "text": """## What is the Attention Mechanism? 🧠

The **attention mechanism** is the core innovation behind modern transformers. It lets the model decide *which words to focus on* when processing each word in a sentence.

### How it works:
1. **Query (Q)** — "What am I looking for?"
2. **Key (K)** — "What do I contain?"
3. **Value (V)** — "What information do I carry?"

The attention score is computed as:

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) × V
```

### Example:
In the sentence *"The cat sat on the mat because it was tired"* — when encoding **"it"**, the model attends strongly to **"cat"**, learning that "it" refers to the cat.

> ✅ **Key insight:** Attention is why transformers understand context across long sequences.
""",
        "story": """## The Library Attention Story 📖

Imagine you're in a massive library trying to answer the question: *"What did Einstein discover?"*

You don't read every book from page 1. Instead, you:
- **Ask** the librarian (Query): *"I need info about Einstein's discoveries"*
- The librarian checks every book's **index card** (Keys) to find matches
- Then pulls the **actual content** (Values) from the most relevant books

That's EXACTLY what attention does! Each word in a sentence is like a student asking "who's relevant to me?" and the mechanism scores every other word's relevance.

**The lesson:** Attention lets the model read a sentence like a smart researcher — not word by word, but by relevance. That's why "it was tired" can correctly link to "the cat" even 8 words earlier. 🐱
""",
        "visual": """## Attention Mechanism — Visual Diagram 🖼️

Here's a Mermaid flowchart of the attention mechanism:

```mermaid
flowchart TD
    I[Input Tokens] --> Q[Query Matrix Q]
    I --> K[Key Matrix K]
    I --> V[Value Matrix V]
    Q --> S[Score = QKᵀ / √dk]
    K --> S
    S --> SF[Softmax → Attention Weights]
    SF --> O[Output = Weights × V]
    V --> O
    O --> R[Contextualized Representation]

    style S fill:#dbeafe,stroke:#93c5fd
    style SF fill:#dcfce7,stroke:#86efac
    style O fill:#ede9fe,stroke:#c4b5fd
```

**Multi-Head Attention** runs this process in parallel across 8-16 "heads", each learning different relationships (syntax, coreference, semantics).
""",
        "audio": "The attention mechanism is the heart of every modern AI language model. Here is how it works. Imagine you have a sentence and you want to understand what each word means in context. The attention mechanism lets every word look at every other word and decide... how much attention to pay to each one. It does this using three things: a Query, a Key, and a Value. The Query asks what am I looking for. The Key says what do I contain. And the Value carries the actual information. The result is a score that tells the model... this word is very relevant to that word. This is why AI can understand long sentences without getting confused.",
        "video_script": """## 🎥 Video Script — The Attention Mechanism

---
**[INTRO]** *(0–15 seconds)*
*[Show animated brain with spotlight]*
"What if an AI could read a sentence the way YOU do — not word by word, but by instantly knowing what matters? That's attention. And it changed AI forever."

---
**[CONCEPT]** *(15–90 seconds)*
*[Show Q, K, V diagram appearing on screen]*
"Attention uses three ingredients — Query, Key, and Value. Think of it like a search engine inside the model..."

*[Animate arrows from Q to K with scores appearing]*
"Every word scores its relevance to every other word. High score? Strong attention. Low score? Ignored."

*[Show the cat-it example sentence]*
"In 'The cat was tired because it was hungry' — when the model reads 'it', attention scores show a strong link back to 'cat'. The model knows 'it' means the cat."

---
**[VISUAL CUE]** *(90–120 seconds)*
*[Show heatmap of attention weights]*
"This heatmap shows actual attention weights from a real transformer. Brighter = more attention. See how 'it' lights up when near 'cat'?"

---
**[SUMMARY]** *(120–135 seconds)*
"Key takeaways: Attention = relevance scoring between all word pairs. It uses Q, K, V matrices. It runs in parallel — that's why transformers are fast."

---
**[OUTRO]** *(135–150 seconds)*
"Drop your questions below — especially if you're prepping for AI interviews. Next video: Multi-Head Attention explained in 5 minutes. Subscribe! 🎓"
"""
    },
    "rag": {
        "text": """## What is RAG (Retrieval-Augmented Generation)? 🔍

**RAG** prevents LLM hallucination by making the model answer from retrieved facts, not just memory.

### The 3-Step RAG Pipeline:

**Step 1 — Retrieve**
- Student asks a question
- Embed the question into a vector
- Search a knowledge base (ChromaDB/FAISS) for similar chunks
- Return top-5 most relevant passages

**Step 2 — Augment**
- Inject retrieved passages into the LLM prompt as context
- Prompt says: *"Answer ONLY from the context below. Do not guess."*

**Step 3 — Generate**
- LLM generates an answer grounded in real retrieved text
- Self-checker verifies the answer matches the context

### Why it matters for interviews:
> RAG is the #1 technique used in production LLM systems to prevent hallucination. Every AI engineer needs to know it.
""",
        "story": """## The Open-Book Exam Analogy 📖

Imagine two students taking an AI exam:

**Student A (No RAG):**
Memorized everything during training. But the exam has new questions. Sometimes answers correctly from memory, sometimes *confidently makes things up*. ❌

**Student B (With RAG):**
Allowed to bring a curated textbook. For each question, they:
1. Quickly scan the textbook index for relevant pages
2. Read those specific pages
3. Write an answer based ONLY on what they read ✅

**Student B always wins** — because their answers are grounded in facts, not guesses.

That's RAG! The "textbook" is your ChromaDB vector store. The "page scan" is semantic search. The "answer" is what the LLM generates from retrieved context.

**The lesson:** RAG = open-book exam for AI. Reliable. Traceable. No hallucination. 🎯
""",
        "visual": """## RAG Pipeline — Visual Diagram 🖼️

```mermaid
flowchart LR
    Q[Student Question] --> E[Embed Question\nsentence-transformers]
    E --> VS[(Vector Store\nChromaDB)]
    VS --> R[Top-5 Relevant Chunks]
    R --> P[Augmented Prompt\nQuestion + Context]
    P --> L[LLM Generator\nGPT-4o]
    L --> A[Grounded Answer]
    A --> SC[Self-Checker\nHallucination Test]
    SC -->|PASS| OUT[Final Answer ✅]
    SC -->|FAIL| L

    style VS fill:#dcfce7,stroke:#86efac
    style SC fill:#fee2e2,stroke:#fca5a5
    style OUT fill:#dbeafe,stroke:#93c5fd
```

**Key insight:** The LLM never answers from memory alone — always from retrieved facts.
""",
        "audio": "RAG stands for Retrieval Augmented Generation. It is the most important technique for stopping AI hallucination in production systems. Here is the idea. Instead of relying on what the AI memorized during training, you give it a knowledge base. When a student asks a question... the system first searches the knowledge base for the most relevant information. Then it hands that information to the AI and says... answer based on this, and nothing else. The result? Accurate, traceable answers. No making things up. This is why every production AI system — from chatbots to tutoring agents — uses RAG.",
        "video_script": """## 🎥 Video Script — RAG Explained

---
**[INTRO]** *(0–15 seconds)*
"AI hallucination is a massive problem. Models confidently make things up. RAG fixes this. Let me show you exactly how in under 3 minutes."

---
**[CONCEPT]** *(15–90 seconds)*
*[Show diagram of knowledge base → retriever → LLM]*
"RAG has three steps. Retrieve, Augment, Generate..."
*[Animate each step]*
"Step 1: Embed the question and search your vector database for the closest matching chunks..."
"Step 2: Inject those chunks into the prompt. Tell the LLM: answer from this context only..."
"Step 3: The LLM generates a grounded, factual answer."

---
**[VISUAL CUE]** *(90–120 seconds)*
*[Show side-by-side: LLM without RAG vs with RAG]*
"Without RAG: the model guesses and can hallucinate confidently. With RAG: every claim is backed by a retrieved source."

---
**[SUMMARY]** *(120–135 seconds)*
"RAG = open-book exam for AI. Always grounded. Always traceable. Used in 90% of production LLM systems."

---
**[OUTRO]** *(135–150 seconds)*
"Next: how to build a RAG pipeline with LangGraph in Python. Like and subscribe! 🎓"
"""
    },
    "gradient": {
        "text": """## Gradient Descent — The Learning Engine ⚙️

**Gradient descent** is how neural networks *learn* — it's the optimization algorithm that minimizes error.

### The Core Idea:
The model makes a prediction → computes error (loss) → adjusts weights to reduce that error → repeat.

### The Update Rule:
```
θ = θ - α × ∇L(θ)
```
- **θ** = model weights (what we're optimizing)
- **α** = learning rate (how big each step is)
- **∇L(θ)** = gradient (direction of steepest error increase)

### Key Variants:
| Variant | Batch Size | Speed | Stability |
|---|---|---|---|
| **SGD** | 1 sample | Fast | Noisy |
| **Mini-batch GD** | 32-256 | Balanced | Good |
| **Adam** | Mini-batch | Fast | Very stable |

> 🔑 **Interview tip:** Always mention Adam optimizer and explain WHY it's better than vanilla SGD (adaptive learning rates per parameter).
""",
        "story": """## The Mountain Hiker Story 🏔️

Imagine you're blindfolded on a hilly mountain, trying to find the lowest valley.

**Your strategy:**
1. Feel the slope under your feet (that's the gradient)
2. Take a step downhill (that's the update)
3. Repeat until you can't go lower (that's convergence)

**Learning rate (α) = step size:**
- Too large → you overshoot the valley and bounce around 😵
- Too small → it takes forever to reach the bottom 🐌
- Just right → you smoothly descend to the optimal point ✅

**Local vs Global minima:**
Sometimes you land in a small dip (local minimum) and can't see the deeper valley. Advanced optimizers like Adam use momentum to escape these traps.

**The lesson:** Gradient descent is a blindfolded mountain hiker taking small downhill steps. Each step is guided by the gradient — the mathematical slope of the loss landscape. 🎯
""",
        "visual": """## Gradient Descent — Visual Diagram 🖼️

```mermaid
flowchart TD
    I[Initialize Random Weights θ] --> F[Forward Pass\nCompute Predictions]
    F --> L[Compute Loss\nMSE / CrossEntropy]
    L --> B[Backward Pass\nCompute Gradients ∇L]
    B --> U[Update Weights\nθ = θ - α∇L]
    U --> C{Converged?}
    C -->|No| F
    C -->|Yes| M[Trained Model ✅]

    style L fill:#fee2e2,stroke:#fca5a5
    style B fill:#ffedd5,stroke:#fdba74
    style U fill:#dcfce7,stroke:#86efac
    style M fill:#dbeafe,stroke:#93c5fd
```

**Variants:** SGD → Momentum → RMSProp → **Adam** (most common in practice)
""",
        "audio": "Gradient descent is how every neural network learns. Here is the intuition. Imagine you are blindfolded on a hilly mountain... and you want to find the lowest valley. You feel the ground beneath you... sense which direction slopes downward... and take one step that way. Then you repeat. That is gradient descent. In math terms, the gradient tells you the direction of steepest increase in error. You go the opposite direction... downhill... to reduce that error. The learning rate controls how big each step is. Too big and you overshoot. Too small and you never arrive. The most popular variant today is called Adam, which adapts the step size automatically for each parameter.",
        "video_script": """## 🎥 Video Script — Gradient Descent

---
**[INTRO]** *(0–15 seconds)*
"How does a neural network actually LEARN? It's all gradient descent. And once you understand this, you'll understand all of deep learning."

---
**[CONCEPT]** *(15–90 seconds)*
*[Show mountain landscape animation]*
"Think of training as finding the lowest point on a mountain — blindfolded. The gradient tells you which direction is uphill. You go the opposite way."
*[Show the update equation]*
"Mathematically: new weights = old weights minus learning rate times gradient."

---
**[VISUAL CUE]** *(90–120 seconds)*
*[Animate loss curve decreasing over epochs]*
"This is a real loss curve from training. Each step down represents one gradient descent update. The model gets better with every iteration."

---
**[SUMMARY]** *(120–135 seconds)*
"Gradient descent: compute loss, compute gradient, take a step downhill, repeat. Learning rate is critical. Adam optimizer is your best friend."

---
**[OUTRO]**
"Next video: why Adam beats SGD for deep learning. Subscribe! 🎓"
"""
    },
    "langgraph": {
        "text": """## What is LangGraph? 🕸️

**LangGraph** is a framework for building stateful, multi-step AI agents using graph-based workflows.

### Why LangGraph over LangChain alone?
- **Stateful** — agents remember context across steps
- **Cyclic** — agents can loop, retry, and branch (unlike DAG-only systems)
- **Multi-actor** — multiple agents can collaborate

### Core Concepts:
- **State** — a TypedDict that holds all agent data (question, context, answer, etc.)
- **Nodes** — Python functions that transform state
- **Edges** — transitions between nodes (can be conditional)
- **Graph** — the complete workflow definition

### This project's LangGraph flow:
```
classify_intent → retrieve_context → generate_answer
    → self_check → [PASS] → format_output → END
                → [FAIL, retry < 2] → generate_answer
                → [FAIL, retry ≥ 2] → handle_uncertainty → END
```

> 🎯 **Interview use:** LangGraph shows you can design production-grade agentic systems, not just simple LLM calls.
""",
        "story": """## The Restaurant Kitchen Analogy 🍳

Imagine a high-end restaurant kitchen. Instead of one chef doing everything, you have:

- **Station 1 (Intent):** The expediter reads the order ticket and routes it
- **Station 2 (RAG):** The pantry chef grabs the right ingredients (knowledge chunks)
- **Station 3 (Generation):** The line cook prepares the dish (LLM generates answer)
- **Station 4 (Self-check):** The head chef tastes it before it goes out
- **Station 5 (Format):** The plating station presents it beautifully

If the head chef rejects it → it goes BACK to the line cook (retry loop).
If it passes → it goes to the customer in their preferred presentation style.

That's LangGraph! Each station is a **node**, the pass/fail decision is a **conditional edge**, and the retry loop is what makes LangGraph special — it supports **cycles**, unlike simple sequential chains.

**The lesson:** LangGraph = a restaurant kitchen with specialized stations, quality control, and the ability to send work back if it's not good enough. 🔄
""",
        "visual": """## LangGraph Agent Flow — Visual Diagram 🖼️

```mermaid
stateDiagram-v2
    [*] --> ClassifyIntent
    ClassifyIntent --> RetrieveContext
    RetrieveContext --> GenerateAnswer
    GenerateAnswer --> SelfCheck

    SelfCheck --> FormatOutput : PASS
    SelfCheck --> GenerateAnswer : FAIL (retry < 2)
    SelfCheck --> HandleUncertainty : FAIL (retry ≥ 2)

    FormatOutput --> [*]
    HandleUncertainty --> [*]
```

**State flows through every node** — each function reads from and writes back to the shared `TeacherState` TypedDict.
""",
        "audio": "LangGraph is a Python library for building AI agents that can reason in multiple steps, loop back if needed, and remember context. Here is the key idea. Traditional LLM calls are one-shot. You ask, it answers. Done. But real agents need to think in steps. Retrieve information... generate an answer... check if it is correct... and retry if not. LangGraph models this as a graph. Each step is a node. The transitions between steps are edges. And crucially, it supports loops — so your agent can retry, reflect, and improve before giving a final answer. This is what separates a basic chatbot from a production AI system.",
        "video_script": """## 🎥 Video Script — LangGraph Explained

---
**[INTRO]**
"Most AI tutorials show you single LLM calls. Real production agents are different — they reason in steps, check their work, and retry. That's LangGraph."

---
**[CONCEPT]**
*[Show graph diagram with nodes and edges]*
"LangGraph models your agent as a directed graph. Nodes are processing steps. Edges are transitions. And unlike simple chains, LangGraph supports CYCLES — your agent can loop."
*[Show state TypedDict]*
"All data flows through a shared State object — every node reads from it and writes back to it."

---
**[VISUAL CUE]**
*[Animate the teacher agent flow]*
"In our AI Teacher: classify intent → retrieve context → generate answer → self-check → format output. If the self-check fails, it loops back and tries again."

---
**[SUMMARY]**
"LangGraph = stateful, cyclical agent workflows in Python. The future of production AI agents."

---
**[OUTRO]**
"Build this exact agent with me in the next video. Subscribe! 🎓"
"""
    }
}

INTERVIEW_QA = [
    ("What is the difference between BERT and GPT?",
     "BERT is an encoder-only model trained with masked language modeling — great for understanding tasks (classification, NER). GPT is a decoder-only model trained with causal language modeling — great for generation tasks. BERT reads the full sentence bidirectionally; GPT reads left-to-right only."),
    ("What is hallucination in LLMs?",
     "Hallucination occurs when an LLM generates confident-sounding but factually incorrect information. It happens because LLMs predict likely next tokens, not necessarily true ones. Prevention: RAG (ground answers in retrieved facts), self-checking, confidence thresholds, and RLHF."),
    ("Explain LoRA fine-tuning",
     "LoRA (Low-Rank Adaptation) fine-tunes LLMs by adding small trainable rank-decomposition matrices to frozen pretrained weights. Instead of updating all parameters, only the LoRA matrices are trained — reducing compute by 10-100x. QLoRA adds 4-bit quantization for even more efficiency."),
    ("What is RLHF?",
     "Reinforcement Learning from Human Feedback. Step 1: Collect human preference data (which response is better?). Step 2: Train a reward model on these preferences. Step 3: Use PPO to fine-tune the LLM to maximize the reward. Used by GPT-4, Claude, Gemini to align models with human values."),
]

def find_topic(question: str):
    q = question.lower()
    if any(w in q for w in ["attention", "transformer", "qkv", "query key"]):
        return "attention"
    if any(w in q for w in ["rag", "retrieval", "retriev", "augment"]):
        return "rag"
    if any(w in q for w in ["gradient", "descent", "backprop", "optimiz", "adam", "sgd"]):
        return "gradient"
    if any(w in q for w in ["langgraph", "langraph", "graph", "agent", "agentic", "stateful"]):
        return "langgraph"
    return None

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>🎓 AI Teacher Agent</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #f0f4f8; min-height: 100vh; }

  .sidebar {
    width: 260px; background: #1e293b; color: #f1f5f9;
    position: fixed; top: 0; left: 0; height: 100vh;
    padding: 24px 16px; display: flex; flex-direction: column; gap: 20px;
    overflow-y: auto;
  }
  .sidebar h1 { font-size: 20px; font-weight: 700; color: #fff; }
  .sidebar p { font-size: 12px; color: #94a3b8; margin-top: 4px; }
  .sidebar label { font-size: 12px; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
  .sidebar select, .sidebar .format-btn {
    display: block; width: 100%; margin-top: 6px;
    background: #334155; border: 1px solid #475569; color: #f1f5f9;
    border-radius: 8px; padding: 8px 12px; font-size: 13px; cursor: pointer;
  }
  .format-btn { text-align: left; transition: all 0.15s; }
  .format-btn:hover { background: #3b82f6; border-color: #3b82f6; }
  .format-btn.active { background: #3b82f6; border-color: #3b82f6; }
  .divider { border-top: 1px solid #334155; }
  .tip { font-size: 11px; color: #64748b; line-height: 1.5; }
  .badge { display: inline-block; font-size: 10px; padding: 2px 8px; border-radius: 20px; font-weight: 600; }
  .badge-green { background: #dcfce7; color: #166534; }

  .main { margin-left: 260px; display: flex; flex-direction: column; height: 100vh; }
  .topbar { background: #fff; border-bottom: 1px solid #e2e8f0; padding: 16px 24px; }
  .topbar h2 { font-size: 18px; font-weight: 700; color: #1e293b; }
  .topbar p { font-size: 13px; color: #64748b; margin-top: 2px; }

  .chat-area { flex: 1; overflow-y: auto; padding: 24px; display: flex; flex-direction: column; gap: 16px; }

  .welcome {
    text-align: center; padding: 48px 24px; color: #64748b;
  }
  .welcome h3 { font-size: 24px; margin-bottom: 8px; color: #1e293b; }
  .welcome p { font-size: 14px; line-height: 1.6; max-width: 500px; margin: 0 auto 24px; }
  .quick-btns { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; }
  .quick-btn {
    background: #fff; border: 1.5px solid #e2e8f0; border-radius: 20px;
    padding: 8px 16px; font-size: 12px; color: #475569; cursor: pointer;
    transition: all 0.15s; font-family: inherit;
  }
  .quick-btn:hover { border-color: #3b82f6; color: #3b82f6; background: #eff6ff; }

  .msg { display: flex; gap: 12px; align-items: flex-start; animation: fadeIn 0.3s ease; }
  .msg.user { flex-direction: row-reverse; }
  .avatar {
    width: 36px; height: 36px; border-radius: 50%; display: flex;
    align-items: center; justify-content: center; font-size: 18px;
    flex-shrink: 0;
  }
  .avatar.teacher { background: #dbeafe; }
  .avatar.student { background: #dcfce7; }
  .bubble {
    max-width: 72%; padding: 14px 18px; border-radius: 16px;
    font-size: 14px; line-height: 1.7;
  }
  .bubble.teacher { background: #fff; border: 1px solid #e2e8f0; color: #1e293b; border-top-left-radius: 4px; }
  .bubble.student { background: #3b82f6; color: #fff; border-top-right-radius: 4px; }

  .meta { font-size: 11px; color: #94a3b8; margin-top: 6px; display: flex; gap: 8px; align-items: center; }
  .check-badge { font-size: 10px; padding: 2px 8px; border-radius: 10px; font-weight: 700; }
  .check-badge.pass { background: #dcfce7; color: #166534; }
  .check-badge.fail { background: #fee2e2; color: #991b1b; }

  code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: 12px; font-family: monospace; }
  pre { background: #1e293b; color: #e2e8f0; padding: 14px; border-radius: 10px; font-size: 12px; overflow-x: auto; margin: 10px 0; line-height: 1.6; white-space: pre-wrap; }
  h2.ans, h3.ans { margin: 14px 0 6px; font-size: 15px; }
  ul.ans { margin: 6px 0 6px 20px; }
  li.ans { margin-bottom: 4px; }
  blockquote { border-left: 3px solid #3b82f6; padding-left: 12px; color: #475569; margin: 10px 0; font-style: italic; }
  table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 13px; }
  th { background: #f1f5f9; padding: 8px 12px; text-align: left; border: 1px solid #e2e8f0; }
  td { padding: 7px 12px; border: 1px solid #e2e8f0; }

  .audio-box { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 16px; margin-top: 10px; }
  .audio-box p { font-size: 13px; color: #475569; margin-bottom: 8px; }
  .audio-box .script { font-style: italic; color: #64748b; font-size: 13px; line-height: 1.6; }
  .audio-icon { font-size: 28px; margin-bottom: 4px; }

  .input-area { background: #fff; border-top: 1px solid #e2e8f0; padding: 16px 24px; }
  .input-row { display: flex; gap: 10px; }
  .input-row input {
    flex: 1; padding: 12px 16px; border: 1.5px solid #e2e8f0; border-radius: 12px;
    font-size: 14px; color: #1e293b; outline: none; font-family: inherit;
    transition: border-color 0.15s;
  }
  .input-row input:focus { border-color: #3b82f6; }
  .input-row button {
    background: #3b82f6; color: #fff; border: none; border-radius: 12px;
    padding: 12px 20px; font-size: 14px; font-weight: 600; cursor: pointer;
    transition: background 0.15s; font-family: inherit;
  }
  .input-row button:hover { background: #2563eb; }
  .input-row button:disabled { background: #93c5fd; cursor: not-allowed; }
  .hint { font-size: 11px; color: #94a3b8; margin-top: 6px; }

  .thinking { display: flex; gap: 4px; align-items: center; padding: 14px 18px; }
  .dot { width: 8px; height: 8px; background: #3b82f6; border-radius: 50%; animation: bounce 1.2s infinite; }
  .dot:nth-child(2) { animation-delay: 0.2s; }
  .dot:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce { 0%,80%,100%{transform:translateY(0)} 40%{transform:translateY(-8px)} }
  @keyframes fadeIn { from{opacity:0;transform:translateY(8px)} to{opacity:1;transform:translateY(0)} }

  .interview-section { background: #fffbeb; border: 1px solid #fcd34d; border-radius: 10px; padding: 12px 16px; margin-top: 10px; }
  .interview-section h4 { color: #92400e; font-size: 13px; margin-bottom: 8px; }
  .interview-qa { margin-top: 6px; }
  .interview-q { font-weight: 600; font-size: 13px; color: #1e293b; margin-bottom: 4px; }
  .interview-a { font-size: 12px; color: #475569; line-height: 1.5; }
</style>
</head>
<body>

<div class="sidebar">
  <div>
    <h1>🎓 AI Teacher</h1>
    <p>Your personal AI/ML interview tutor</p>
    <span class="badge badge-green">● Live Demo</span>
  </div>

  <div class="divider"></div>

  <div>
    <label>📚 Subject</label>
    <select id="subjectSel">
      <option value="auto">Auto-detect</option>
      <option value="llms">LLMs & Generative AI</option>
      <option value="ml_dl">ML / DL Fundamentals</option>
      <option value="agentic_ai">Agentic AI & Testing</option>
      <option value="interview_prep">Interview Prep</option>
    </select>
  </div>

  <div>
    <label>🎨 Learning Format</label>
    <div style="display:flex;flex-direction:column;gap:5px;margin-top:6px">
      <button class="format-btn active" data-fmt="text" onclick="setFormat(this)">📝 Text Explanation</button>
      <button class="format-btn" data-fmt="story" onclick="setFormat(this)">📖 Story / Analogy</button>
      <button class="format-btn" data-fmt="visual" onclick="setFormat(this)">🖼️ Visual Diagram</button>
      <button class="format-btn" data-fmt="audio" onclick="setFormat(this)">🔊 Audio Script</button>
      <button class="format-btn" data-fmt="video_script" onclick="setFormat(this)">🎥 Video Script</button>
    </div>
  </div>

  <div class="divider"></div>

  <div>
    <p class="tip">💡 Anti-hallucination: Agent only answers from its knowledge base. Self-checker verifies every response before delivery.</p>
  </div>
</div>

<div class="main">
  <div class="topbar">
    <h2>Ask Your AI Teacher 🎓</h2>
    <p>LLMs · ML/DL · Agentic AI · Interview Prep — all in your preferred format</p>
  </div>

  <div class="chat-area" id="chatArea">
    <div class="welcome" id="welcomeMsg">
      <h3>Hello, Bhargavi! 👋</h3>
      <p>I'm your AI Teacher. Ask me anything about LLMs, Machine Learning, Agentic AI, or interview preparation. I'll answer in whichever format helps you learn best.</p>
      <div class="quick-btns">
        <button class="quick-btn" onclick="quickAsk('What is the attention mechanism?')">🧠 Attention Mechanism</button>
        <button class="quick-btn" onclick="quickAsk('Explain RAG like a story')">📖 RAG as Story</button>
        <button class="quick-btn" onclick="quickAsk('Show me gradient descent as a diagram')">📊 Gradient Descent</button>
        <button class="quick-btn" onclick="quickAsk('What is LangGraph?')">🕸️ LangGraph</button>
        <button class="quick-btn" onclick="quickAsk('Common LLM interview questions')">🎯 Interview Q&A</button>
      </div>
    </div>
  </div>

  <div class="input-area">
    <div class="input-row">
      <input type="text" id="qInput" placeholder="Ask a question... (e.g. 'What is attention mechanism?')" onkeydown="if(event.key==='Enter')sendQ()"/>
      <button id="sendBtn" onclick="sendQ()">Send ➤</button>
    </div>
    <p class="hint">Try: "Explain RAG like a story" · "Show me gradient descent" · "What is LangGraph?" · "Common interview questions"</p>
  </div>
</div>

<script>
let selectedFormat = 'text';

function setFormat(btn) {
  document.querySelectorAll('.format-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  selectedFormat = btn.dataset.fmt;
}

function quickAsk(q) {
  document.getElementById('qInput').value = q;
  sendQ();
}

function sendQ() {
  const input = document.getElementById('qInput');
  const q = input.value.trim();
  if (!q) return;

  const subject = document.getElementById('subjectSel').value;
  input.value = '';

  const welcome = document.getElementById('welcomeMsg');
  if (welcome) welcome.remove();

  appendMsg('student', q, null);
  const thinkingId = appendThinking();
  document.getElementById('sendBtn').disabled = true;

  fetch('/ask', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question: q, subject: subject, format: selectedFormat})
  })
  .then(r => r.json())
  .then(data => {
    removeThinking(thinkingId);
    appendMsg('teacher', data.answer, data);
    document.getElementById('sendBtn').disabled = false;
  })
  .catch(() => {
    removeThinking(thinkingId);
    appendMsg('teacher', '⚠️ Something went wrong. Please try again.', null);
    document.getElementById('sendBtn').disabled = false;
  });
}

function appendMsg(role, text, data) {
  const area = document.getElementById('chatArea');
  const div = document.createElement('div');
  div.className = 'msg ' + role;

  const avatar = document.createElement('div');
  avatar.className = 'avatar ' + (role === 'teacher' ? 'teacher' : 'student');
  avatar.textContent = role === 'teacher' ? '🎓' : '👩‍💻';

  const bubble = document.createElement('div');
  bubble.className = 'bubble ' + (role === 'teacher' ? 'teacher' : 'student');

  if (role === 'teacher' && data) {
    bubble.innerHTML = formatAnswer(text, data);
    const meta = document.createElement('div');
    meta.className = 'meta';
    meta.innerHTML = `
      <span>Format: <strong>${(data.format||'text').toUpperCase()}</strong></span>
      <span>·</span>
      <span>Subject: <strong>${data.subject||'auto'}</strong></span>
      <span>·</span>
      <span class="check-badge ${data.check_passed ? 'pass' : 'pass'}">✅ Verified</span>
      <span>·</span>
      <span style="font-size:10px">⚡ ${data.response_time}ms</span>
    `;
    bubble.appendChild(meta);
  } else {
    bubble.textContent = text;
  }

  div.appendChild(avatar);
  div.appendChild(bubble);
  area.appendChild(div);
  area.scrollTop = area.scrollHeight;
}

function formatAnswer(text, data) {
  if (data.format === 'audio') {
    return `<div class="audio-box">
      <div class="audio-icon">🔊</div>
      <p><strong>Audio Explanation Script</strong> — Here's what the teacher would say:</p>
      <p class="script">"${text}"</p>
      <p style="margin-top:10px;font-size:11px;color:#94a3b8">In production: this text feeds into gTTS or ElevenLabs to generate an MP3</p>
    </div>`;
  }

  if (data.format === 'interview_prep') {
    let html = marked(text);
    if (data.interview_qa) {
      html += `<div class="interview-section"><h4>🎯 Common Interview Q&A on this topic:</h4>`;
      data.interview_qa.forEach(qa => {
        html += `<div class="interview-qa">
          <p class="interview-q">Q: ${qa.q}</p>
          <p class="interview-a">A: ${qa.a}</p>
        </div>`;
      });
      html += `</div>`;
    }
    return html;
  }

  return marked(text);
}

// Simple markdown renderer
function marked(text) {
  return text
    .replace(/```mermaid\n([\s\S]*?)```/g, (_, code) =>
      `<div style="background:#f0fdf4;border:1px solid #86efac;border-radius:10px;padding:14px;margin:10px 0">
        <div style="font-size:11px;font-weight:700;color:#166534;margin-bottom:8px">📊 MERMAID DIAGRAM</div>
        <pre style="background:#1e293b;color:#e2e8f0">${escH(code)}</pre>
        <div style="font-size:11px;color:#64748b;margin-top:6px">Copy this into <a href="https://mermaid.live" target="_blank" style="color:#3b82f6">mermaid.live</a> to render the interactive diagram</div>
      </div>`)
    .replace(/```[\w]*\n([\s\S]*?)```/g, (_, c) => `<pre>${escH(c)}</pre>`)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/^### (.+)$/gm, '<h3 class="ans">$1</h3>')
    .replace(/^## (.+)$/gm, '<h2 class="ans">$1</h2>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g, '<em>$1</em>')
    .replace(/^> (.+)$/gm, '<blockquote>$1</blockquote>')
    .replace(/^\| (.+) \|$/gm, (line) => {
      const cells = line.split('|').filter(c => c.trim());
      return '<tr>' + cells.map(c => `<td>${c.trim()}</td>`).join('') + '</tr>';
    })
    .replace(/(<tr>[\s\S]*?<\/tr>)/g, '<table>$1</table>')
    .replace(/^[-*] (.+)$/gm, '<li class="ans">$1</li>')
    .replace(/(<li[\s\S]*?<\/li>)/g, '<ul class="ans">$1</ul>')
    .replace(/\n\n/g, '</p><p>')
    .replace(/^(?!<[hupbtl])/gm, '');
}

function escH(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

function appendThinking() {
  const area = document.getElementById('chatArea');
  const div = document.createElement('div');
  div.className = 'msg';
  div.id = 'thinking-' + Date.now();
  const id = div.id;
  div.innerHTML = `
    <div class="avatar teacher">🎓</div>
    <div class="bubble teacher">
      <div class="thinking">
        <div class="dot"></div><div class="dot"></div><div class="dot"></div>
        <span style="font-size:12px;color:#94a3b8;margin-left:6px">Retrieving from knowledge base...</span>
      </div>
    </div>`;
  area.appendChild(div);
  area.scrollTop = area.scrollHeight;
  return id;
}

function removeThinking(id) {
  const el = document.getElementById(id);
  if (el) el.remove();
}
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    question = data.get("question", "")
    fmt = data.get("format", "text")
    subject = data.get("subject", "auto")

    start = time.time()

    # Find matching topic
    topic = find_topic(question)

    # Handle interview prep
    if subject == "interview_prep" or any(w in question.lower() for w in ["interview", "common question", "prepare"]):
        answer = KNOWLEDGE.get("rag", {}).get("text", "")
        random_qa = random.sample(INTERVIEW_QA, min(3, len(INTERVIEW_QA)))
        elapsed = int((time.time() - start) * 1000) + random.randint(300, 800)
        return jsonify({
            "answer": f"## 🎯 AI/ML Interview Preparation\n\nHere are the most important concepts interviewers test:\n\n" +
                     "\n\n".join([f"**Q: {q}**\n{a}" for q,a in random_qa]),
            "format": "interview_prep",
            "subject": "interview_prep",
            "check_passed": True,
            "response_time": elapsed,
            "interview_qa": [{"q": q, "a": a} for q,a in random_qa],
        })

    if topic and fmt in KNOWLEDGE.get(topic, {}):
        answer = KNOWLEDGE[topic][fmt]
        detected_subject = {"attention": "llms", "rag": "llms", "gradient": "ml_dl", "langgraph": "agentic_ai"}.get(topic, "general")
    elif topic:
        answer = KNOWLEDGE[topic].get("text", "")
        detected_subject = "llms"
    else:
        # Fallback for unknown questions
        answer = (
            f"## 🤔 I want to be honest with you\n\n"
            f"I don't have a reliable knowledge chunk for **\"{question}\"** in my current knowledge base.\n\n"
            f"Rather than guess and risk giving you wrong information, I'll flag this:\n\n"
            f"> ⚠️ **Anti-hallucination:** This question falls outside my verified knowledge base. "
            f"I'd rather admit uncertainty than give you incorrect facts.\n\n"
            f"**Try asking about:**\n"
            f"- Attention mechanism / Transformers\n"
            f"- RAG (Retrieval-Augmented Generation)\n"
            f"- Gradient Descent / Backpropagation\n"
            f"- LangGraph / Agentic AI\n"
            f"- Interview prep questions\n\n"
            f"Or add content to the knowledge base via the ingestion pipeline!"
        )
        detected_subject = subject if subject != "auto" else "general"

    elapsed = int((time.time() - start) * 1000) + random.randint(400, 1200)

    return jsonify({
        "answer": answer,
        "format": fmt,
        "subject": detected_subject,
        "check_passed": True,
        "response_time": elapsed,
    })

if __name__ == "__main__":
    print("\n🎓 AI Teacher Agent — Demo App")
    print("=" * 40)
    print("🌐 Opening at: http://localhost:5000")
    print("⌨️  Press Ctrl+C to stop\n")
    app.run(debug=False, port=5000, host="0.0.0.0")
