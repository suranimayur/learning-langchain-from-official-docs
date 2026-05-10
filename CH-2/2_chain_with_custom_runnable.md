# 🎨 Custom Runnables: Building Intelligent Chain Components

> **Transform your chains with custom logic and create powerful AI workflows**

---

## 📋 Table of Contents

- [Overview](#overview)
- [What are Custom Runnables?](#what-are-custom-runnables)
- [Building a Social Media Generator](#building-a-social-media-generator)
- [Step-by-Step Implementation](#step-by-step-implementation)
- [Advanced Patterns](#advanced-patterns)
- [Key Takeaways](#key-takeaways)

---

## 🎯 Overview

This tutorial takes your LangChain skills to the next level by introducing **Custom Runnables** - user-defined functions that can be seamlessly integrated into chains. You'll build a real-world application that transforms simple questions into professional LinkedIn posts.

### What You'll Build

A multi-stage AI pipeline that:
1. Answers user questions
2. Transforms answers into dictionary format
3. Generates professional LinkedIn content

**Example Flow:**
```
"What is the capital of India?" 
    ↓
"New Delhi" 
    ↓
{"input": "New Delhi"} 
    ↓
"📍 Quick fact: the capital of India is New Delhi..."
```

---

## 🧩 What are Custom Runnables?

### The Problem

Standard chains work great for simple workflows, but what if you need to:
- Transform data between chain stages
- Add custom business logic
- Convert between different data formats
- Implement conditional processing

### The Solution: RunnableLambda

`RunnableLambda` wraps any Python function and makes it compatible with LangChain chains.

```python
from langchain_core.runnables import RunnableLambda

# Define your custom function
def my_custom_logic(input_data):
    # Your custom processing here
    return processed_data

# Wrap it as a Runnable
custom_runnable = RunnableLambda(my_custom_logic)
```

**Benefits:**
- ✅ Full control over data transformation
- ✅ Type-safe integration with chains
- ✅ Reusable across multiple workflows
- ✅ Easy to test and debug

---

## 🚀 Building a Social Media Generator

### Architecture Overview

```
┌─────────────────┐
│  User Question  │
└────────┬────────┘
         │
    ┌────▼─────┐
    │ Prompt   │ ← "You are a helpful assistant"
    │ Template │
    └────┬─────┘
         │
    ┌────▼─────┐
    │   LLM    │ ← Generates answer
    └────┬─────┘
         │
    ┌────▼─────┐
    │  String  │ ← Extracts text
    │  Parser  │
    └────┬─────┘
         │
    ┌────▼─────────────┐
    │ Dictionary Maker │ ← Custom Runnable!
    │  (Custom Logic)  │
    └────┬─────────────┘
         │
    ┌────▼──────────┐
    │ LinkedIn Post │ ← "Create a post for..."
    │   Template    │
    └────┬──────────┘
         │
    ┌────▼─────┐
    │   LLM    │ ← Generates LinkedIn post
    └────┬─────┘
         │
    ┌────▼─────┐
    │  String  │ ← Final output
    │  Parser  │
    └──────────┘
```

---

## 📝 Step-by-Step Implementation

### Setup & Configuration

```python
from multiprocessing.sharedctypes import Value
from langchain_openai import ChatOpenAI
import os 
from dotenv import load_dotenv

load_dotenv()

# Verify API key
if os.environ.get("OPENAI_API_KEY"):
    print("OpenAI API key found")
else:
    ValueError("OpenAI API key not found")

# Import required components
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.runnables import RunnableSequence, RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Initialize LLM
llm_openai = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
```

---

### Stage 1: Question Answering Chain

#### Task 1: Create the Initial Prompt

```python
# Define the prompt template for answering questions
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant"),
    ("human", "{input}")
])
```

**Purpose:** This template formats user questions for the LLM.

---

#### Task 2: Initialize the LLM

```python
llm_openai = ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

**Configuration:**
- `model="gpt-4o-mini"`: Fast and cost-effective
- `temperature=0`: Ensures consistent, factual responses

---

#### Task 3: Add Output Parser

```python
str_parser = StrOutputParser()
```

**Purpose:** Converts the LLM's response object into a plain string.

---

### Stage 2: Custom Dictionary Maker

#### Task 4: Create the Custom Runnable

This is where the magic happens! We'll create a custom function that transforms a string into a dictionary.

```python
from langchain_core.runnables import RunnableLambda

def dictionary_maker(text: str) -> dict:
    """
    Transforms a string into a dictionary with 'input' key.
    
    Args:
        text (str): The input text to transform
        
    Returns:
        dict: Dictionary with 'input' key containing the text
    """
    return {"input": text}

# Wrap the function as a Runnable
dictionary_maker_runnable = RunnableLambda(dictionary_maker)
```

**Why this matters:**
- The next prompt template expects a dictionary with an `"input"` key
- This custom runnable bridges the gap between string output and dictionary input
- It's reusable across different chains

---

### Stage 3: LinkedIn Post Generation

#### Task 5: Create LinkedIn Post Template

```python
prompt_post = ChatPromptTemplate.from_messages(
    messages=[
        ("system", "You are a helpful social media content generator"),
        ("human", "Create a post for following text for LinkedIn: {input}")
    ]   
)
```

**Key Features:**
- Professional tone for LinkedIn
- Expects `{input}` variable from our dictionary maker
- Generates engaging, platform-appropriate content

---

#### Task 6: Initialize LLM for Post Generation

```python
llm_openai = ChatOpenAI(model="gpt-4o-mini", temperature=0)
```

---

#### Task 7: Add Final Output Parser

```python
str_parser = StrOutputParser()
```

---

### 🔗 Assembling the Complete Chain

Now we connect all the pieces using the pipe operator:

```python
chain = (
    prompt_template |           # Format the question
    llm_openai |                # Answer the question
    str_parser |                # Extract the answer text
    dictionary_maker_runnable | # Transform to dictionary
    prompt_post |               # Format for LinkedIn
    llm_openai |                # Generate LinkedIn post
    str_parser                  # Extract final post
)
```

---

### 🎬 Running the Chain

```python
result = chain.invoke({"input": "What is capital of India"})
print(result)
```

**Output:**
```
Quick fact: the capital of India is New Delhi.

As the seat of the central government, New Delhi is a major hub for policy, 
diplomacy and administration — and, as part of the larger Delhi NCR, it connects 
to a broad commercial and cultural ecosystem. For anyone doing business, policy 
work, or building partnerships in India, understanding New Delhi's role is a 
good starting point.

Have you worked or partnered with teams there? I'd love to hear your experiences.

#India #NewDelhi #Business #Policy #GlobalMarkets
```

---

## 🎓 Advanced Patterns

### Pattern 1: Type-Safe Custom Runnables

Always use type hints for better code quality:

```python
def dictionary_maker(text: str) -> dict:
    return {"input": text}
```

**Benefits:**
- Better IDE support
- Easier debugging
- Self-documenting code

---

### Pattern 2: Error Handling

Add validation to your custom runnables:

```python
def safe_dictionary_maker(text: str) -> dict:
    if not isinstance(text, str):
        raise TypeError(f"Expected string, got {type(text)}")
    
    if not text.strip():
        raise ValueError("Input text cannot be empty")
    
    return {"input": text}

safe_runnable = RunnableLambda(safe_dictionary_maker)
```

---

### Pattern 3: Configurable Custom Runnables

Make your runnables more flexible:

```python
def create_dictionary_maker(key_name: str = "input"):
    """Factory function for creating custom dictionary makers"""
    def dictionary_maker(text: str) -> dict:
        return {key_name: text}
    
    return RunnableLambda(dictionary_maker)

# Create different versions
input_maker = create_dictionary_maker("input")
query_maker = create_dictionary_maker("query")
text_maker = create_dictionary_maker("text")
```

---

## 💡 Key Takeaways

### Core Concepts

1. **Custom Runnables bridge gaps** between chain components
2. **RunnableLambda wraps any function** into a chain-compatible component
3. **Type hints improve reliability** and developer experience
4. **Data transformation is crucial** for complex workflows

### Best Practices

✅ **Use descriptive function names** - `dictionary_maker` is better than `transform`  
✅ **Add type hints** - Helps catch errors early  
✅ **Keep functions focused** - Each runnable should do one thing well  
✅ **Document your logic** - Future you will thank you  
✅ **Test independently** - Verify custom runnables work before chaining

### Common Use Cases

- 🔄 **Data transformation** - Convert between formats
- 🎯 **Business logic** - Apply domain-specific rules
- 🔍 **Validation** - Check data before processing
- 📊 **Aggregation** - Combine multiple inputs
- 🎨 **Formatting** - Prepare data for specific outputs

---

## 🚀 What's Next?

Now that you can create custom runnables, explore:

- **Parallel Chains** - Run multiple chains simultaneously
- **Conditional Chains** - Add branching logic based on content
- **Async Runnables** - Handle concurrent operations
- **Stateful Runnables** - Maintain context across invocations

---

## 📚 Additional Resources

- [LangChain Runnables Documentation](https://python.langchain.com/docs/expression_language/)
- [Custom Chain Components Guide](https://python.langchain.com/docs/modules/chains/)
- [Type Hints in Python](https://docs.python.org/3/library/typing.html)

---

**Build smarter chains! 🎨✨**
