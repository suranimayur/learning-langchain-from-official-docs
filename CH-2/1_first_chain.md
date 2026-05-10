# 🔗 Building Your First LangChain Chain

> **Master the fundamentals of LangChain chains and learn how to compose AI workflows**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Setup & Configuration](#setup--configuration)
- [Understanding Chains](#understanding-chains)
- [Manual vs Chain Invocation](#manual-vs-chain-invocation)
- [Key Takeaways](#key-takeaways)

---

## 🎯 Overview

This tutorial introduces you to the core concept of **Chains** in LangChain - a powerful abstraction that allows you to compose multiple components into a unified workflow. You'll learn how to build, invoke, and optimize chains for AI-powered applications.

### What You'll Learn

✅ Setting up LangChain with OpenAI  
✅ Creating prompt templates  
✅ Building your first chain  
✅ Understanding manual vs automated invocation  
✅ Using RunnableSequence for explicit chain construction

---

## 🛠️ Setup & Configuration

### Environment Setup

First, we need to configure our environment and verify API credentials:

```python
import dotenv
from langchain_openai import ChatOpenAI
import os 
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Verify API key
if os.environ.get("OPENAI_API_KEY"):
    print("API Key found")
else:
    raise ValueError("API Key not found")
```

### Import Required Components

```python
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableSequence
```

---

## 🔗 Understanding Chains

A **Chain** in LangChain is a sequence of components that work together to process input and produce output. Think of it as a pipeline where data flows through multiple stages.

### The Three Core Components

#### 1️⃣ **Prompt Template**

The prompt template defines how user input is formatted before being sent to the LLM.

```python
# Task 1: Create a Prompt Template
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    ("human", "{input}")
])
```

**Why it matters:** Prompt templates ensure consistent formatting and allow for dynamic variable injection.

---

#### 2️⃣ **Language Model (LLM)**

The LLM processes the formatted prompt and generates a response.

```python
# Task 2: Initialize the LLM
llm_openai = ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

**Configuration:**
- `model`: Specifies which OpenAI model to use
- `temperature=0`: Ensures deterministic, consistent outputs

---

#### 3️⃣ **Output Parser**

The output parser converts the LLM's response into a usable format (typically a string).

```python
# Task 3: Create String Parser
str_parser = StrOutputParser()
```

---

## 🔄 Manual vs Chain Invocation

### ❌ Manual Invocation (The Hard Way)

Without chains, you need to manually invoke each component:

```python
# Step 1: Format the prompt
template = prompt_template.invoke({"input": "What's the capital of Russia?"})

# Step 2: Get LLM response
res = llm_openai.invoke(template)

# Step 3: Extract content
final_result = res.content
```

**Problems with this approach:**
- Verbose and repetitive
- Error-prone
- Difficult to maintain
- No automatic data flow

---

### ✅ Chain Invocation (The Smart Way)

Chains automate the entire workflow with a single invocation:

```python
# Build the chain using the pipe operator
chain = prompt_template | llm_openai | str_parser

# Invoke the entire chain with one call
result = chain.invoke({"input": "What's the capital of Russia?"})
```

**Output:**
```
'The capital of Russia is Moscow.'
```

**Benefits:**
- ✨ Clean and readable
- 🚀 Automatic data flow between components
- 🔧 Easy to modify and extend
- 🎯 Single point of invocation

---

### 🔧 Alternative: Using RunnableSequence

For more explicit chain construction, you can use `RunnableSequence`:

```python
from langchain_core.runnables import RunnableSequence

# Explicitly define the sequence
chain_1 = RunnableSequence(prompt_template, llm_openai, str_parser)

# Invoke the chain
result = chain_1.invoke({"input": "What is the capital of France?"})
```

**Output:**
```
'The capital of France is Paris.'
```

**When to use RunnableSequence:**
- When you need explicit control over the chain structure
- For debugging complex chains
- When working with legacy code

---

## 💡 Key Takeaways

### Core Concepts

1. **Chains are composable** - You can combine multiple components using the `|` operator
2. **Data flows automatically** - Each component's output becomes the next component's input
3. **Type safety matters** - Components must have compatible input/output types
4. **Reusability** - Once defined, chains can be invoked multiple times with different inputs

### Best Practices

✅ **Always validate API keys** before running chains  
✅ **Use temperature=0** for consistent, reproducible results  
✅ **Name your chains descriptively** for better code readability  
✅ **Test each component individually** before chaining them together  
✅ **Use prompt templates** instead of hardcoded strings

---

## 🎓 What's Next?

Now that you understand basic chains, you're ready to explore:

- **Custom Runnables** - Create your own chain components
- **Parallel Chains** - Run multiple chains simultaneously
- **Conditional Chains** - Add branching logic to your workflows
- **Advanced Output Parsing** - Work with structured data

---

## 📚 Additional Resources

- [LangChain Documentation](https://python.langchain.com/docs/get_started/introduction)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [Prompt Engineering Guide](https://www.promptingguide.ai/)

---

**Happy Chaining! 🚀**
