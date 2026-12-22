# Self-improving RAG with reinforcement learning

A retrieval-augmented generation (RAG) system that learns how to rank its own documents. FAISS retrieves candidates, a small PyTorch policy network scores them, a Groq-hosted Llama model answers from the top three, and a policy gradient update moves the ranker toward orderings that earn a higher reward. It runs as a Google Colab notebook.

The article behind this repo: [Building a self-improving RAG system with reinforcement learning](https://pub.towardsai.net/building-a-self-improving-rag-system-with-reinforcement-learning-dbf51df5a966) (Towards AI).

## 📋 Overview

The system combines:
- 🔍 RAG (Retrieval-Augmented Generation) for context-aware responses
- 🧠 Reinforcement Learning for optimizing document retrieval
- 🤖 A reward built from query-answer word overlap (70%) and document diversity (30%)
- 📈 Policy gradient methods for learning optimal retrieval strategies

## ⭐ Features

- 🎯 Custom PolicyNetwork for document re-ranking
- 💨 FAISS vector store for efficient document retrieval
- 🔤 HuggingFace embeddings (all-MiniLM-L6-v2)
- 🌐 Groq LLM integration (llama-3.3-70b-versatile)
- 🎭 Reward calculated from word overlap and document diversity
- 📚 Policy gradient training over query-answer pairs

## 🛠️ Requirements

```
torch
numpy
langchain
faiss-cpu
transformers
langchain_groq
```

## 📦 Installation

1. Clone the repository:
```bash
git clone https://github.com/subrata-samanta/RL-Self-Improving-RAG.git
cd RL-Self-Improving-RAG
```
2. Install the required packages:
```bash
pip install torch numpy langchain faiss-cpu transformers langchain_groq
```
3. Set up your Groq API key as an environment variable:
```bash
export GROQ_API_KEY='your-api-key'
```

## 💻 Usage

1. Initialize the RAG-RL system:
```python
rag_system = RLRAGSystem("your_data.txt")
```

2. Prepare your training data (queries and corresponding answers)

3. Train the system:
```python
train_rag(rag_system, queries, answers, epochs=50)
```

4. Use the trained system for inference:
```python
test_query = "Your question here?"
documents = rag_system.retriever.get_relevant_documents(test_query)
```

## 🏗️ Architecture

- **PolicyNetwork**: Neural network that learns to score and rank documents
- **RLRAGSystem**: Main class that integrates:
  - 📝 Document loading and chunking
  - 🔢 Embedding generation
  - 🔍 Document retrieval
  - 🎯 Policy-based learning
  - ⚖️ Reward calculation
  - 🤖 LLM integration

## 🎓 Training Process

The system learns through:
1. Initial document retrieval using FAISS
2. Document scoring using the policy network
3. Sampling document order based on scores
4. Generating answers using the LLM
5. Computing rewards from word overlap and document diversity
6. Updating the policy network using policy gradients

## 📄 License

MIT License

## 🤝 Contributing

Feel free to open issues and pull requests for improvements!

## Related projects

- [Self-Healing-RAG](https://github.com/subrata-samanta/Self-Healing-RAG): corrective RAG with HyDE, reranking and web-search fallback
- [Adaptive-RAG](https://github.com/subrata-samanta/Adaptive-RAG): LangGraph agent that routes each question to a vector store or web search
- [Hybrid-Graph-RAG-Financial-Analyser](https://github.com/subrata-samanta/Hybrid-Graph-RAG-Financial-Analyser): Neo4j knowledge graph plus vector search over an annual report
