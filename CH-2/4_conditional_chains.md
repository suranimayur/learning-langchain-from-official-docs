# 🔀 Conditional Chains: Intelligent Decision-Making in AI Workflows

> **Build smart AI systems that adapt their behavior based on content analysis and sentiment**

---

## 📋 Table of Contents

- [Overview](#overview)
- [What are Conditional Chains?](#what-are-conditional-chains)
- [Understanding RunnableBranch](#understanding-runnablebranch)
- [Building a Sentiment-Aware Content Generator](#building-a-sentiment-aware-content-generator)
- [Implementation Guide](#implementation-guide)
- [Advanced Patterns](#advanced-patterns)
- [Troubleshooting](#troubleshooting)
- [Key Takeaways](#key-takeaways)

---

## 🎯 Overview

This tutorial introduces **Conditional Chains** - the most sophisticated chain pattern that enables your AI workflows to make intelligent decisions based on content analysis. You'll build a sentiment-aware social media generator that automatically routes content to different platforms based on whether a movie review is positive or negative.

### What You'll Build

An intelligent content routing system that:
1. Analyzes movie review sentiment (positive/negative)
2. Routes positive reviews to Instagram (visual platform)
3. Routes negative reviews to LinkedIn (professional platform)
4. Generates platform-appropriate content automatically

**Decision Flow:**
```
Movie Review Input
        ↓
   Sentiment Analysis
        ↓
    ┌───┴───┐
    │       │
Positive  Negative
    │       │
    ↓       ↓
Instagram LinkedIn
  Post     Post
```

---

## 🧠 What are Conditional Chains?

### The Linear Problem

Standard chains always execute the same way:

```python
# Always does the same thing - no flexibility!
chain = prompt | llm | parser | action
```

**Limitations:**
- ❌ No decision-making capability
- ❌ Can't adapt to different inputs
- ❌ One-size-fits-all approach
- ❌ Inefficient for varied use cases

---

### The Conditional Solution

Conditional chains make decisions based on input:

```python
from langchain_core.runnables import RunnableBranch

# Smart decision-making!
conditional_chain = RunnableBranch(
    (condition1, action1),  # If condition1 is true, do action1
    (condition2, action2),  # Else if condition2 is true, do action2
    default_action          # Else do default_action
)
```

**Benefits:**
- ✅ **Intelligent routing** based on content
- ✅ **Adaptive behavior** for different scenarios
- ✅ **Efficient processing** - only runs necessary chains
- ✅ **Complex workflows** with branching logic

---

## 🌿 Understanding RunnableBranch

### Anatomy of a Branch

```python
RunnableBranch(
    (condition_function, action_if_true),
    (another_condition, another_action),
    default_action  # Executed if no conditions match
)
```

### How Conditions Work

Conditions are **lambda functions** that return `True` or `False`:

```python
# Simple condition: check if string contains "positive"
(lambda x: "positive" in x, positive_handler)

# Complex condition: check multiple criteria
(lambda x: "positive" in x and len(x) > 10, detailed_positive_handler)
```

### Execution Flow

```
Input → Condition 1 → True? → Execute Action 1 → Done
            ↓ False
        Condition 2 → True? → Execute Action 2 → Done
            ↓ False
        Default Action → Done
```

---

## 🏗️ Building a Sentiment-Aware Content Generator

### System Architecture

```
┌──────────────────────────────────────────────────────────┐
│                   Sentiment Analysis Pipeline             │
│                                                           │
│  User Review → Prompt → LLM → Structured Output          │
│                                    ↓                      │
│                          {"movie_summary_flag": "positive"}│
└────────────────────────┬─────────────────────────────────┘
                         │
                    Extract Flag
                         │
                    ┌────▼────┐
                    │ Branch  │
                    │Decision │
                    └────┬────┘
                         │
         ┌───────────────┴───────────────┐
         │                               │
    "positive"?                      "negative"?
         │                               │
    ┌────▼─────┐                   ┌────▼─────┐
    │Instagram │                   │ LinkedIn │
    │  Chain   │                   │  Chain   │
    │          │                   │          │
    │ Visual,  │                   │Professional│
    │ Casual   │                   │ Detailed │
    └──────────┘                   └──────────┘
```

---

## 📝 Implementation Guide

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
from langchain_core.runnables import RunnableSequence, RunnableLambda, RunnableParallel, RunnableBranch
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Initialize LLM
llm_openai = ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
```

---

### Stage 1: Structured Output with Pydantic

#### Define the Schema

```python
from pydantic import BaseModel
from typing import Literal

class llm_schema(BaseModel):
    """Schema for movie review sentiment classification"""
    movie_summary_flag: Literal["positive", "Negative"]
```

**Why Pydantic?**
- ✅ **Type safety** - Ensures output is always "positive" or "Negative"
- ✅ **Validation** - Automatic error checking
- ✅ **Structured data** - Easy to work with programmatically

#### Create Structured Output LLM

```python
llm_structured_output = llm_openai.with_structured_output(llm_schema)

# Test it
result = llm_structured_output.invoke("The movie was horrible")
print(result)  # llm_schema(movie_summary_flag='Negative')
```

---

### Stage 2: Sentiment Analysis Chain

#### Task 1: Create Review Analysis Prompt

```python
prompt_template = ChatPromptTemplate.from_messages([
    ("system", "You are a movie review evaluator"),
    ("human", "please categorize the movie review as positive or negative: {input}")
])
```

#### Task 2: Extract Sentiment Flag

```python
from langchain_core.runnables import RunnableLambda

def pydantic_json(input: llm_schema) -> str:
    """
    Extracts the sentiment flag from Pydantic model
    
    Args:
        input (llm_schema): Pydantic model with sentiment
        
    Returns:
        str: "positive" or "Negative"
    """
    return input.model_dump()["movie_summary_flag"]

pydantic_json_lambda = RunnableLambda(pydantic_json)
```

**Testing:**
```python
result = llm_structured_output.invoke("This is good movie")
print(result.model_dump())  # {'movie_summary_flag': 'positive'}
print(result.model_dump()["movie_summary_flag"])  # 'positive'
```

---

### Stage 3: Platform-Specific Chains

#### LinkedIn Chain (Professional Content)

```python
# LinkedIn Prompt
linkedin_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful linkedin post generator that can help users with their LinkedIn profiles."),
    ("human", "Create a post for following text for LinkedIn: {text}")
])

# LinkedIn LLM
llm_openai = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.0)

# String Parser
str_parser = StrOutputParser()

# Assemble LinkedIn Chain
linkedin_chain = linkedin_prompt | llm_openai | str_parser
```

---

#### Instagram Chain (Visual Content)

```python
def insta_chain(text):
    """
    Instagram content generator with type-safe input handling
    
    Args:
        text: Either a string or dict containing text
        
    Returns:
        str: Instagram-formatted post
    """
    # Handle both string and dict inputs
    if isinstance(text, dict):
        text = text["text"]
    
    # Create Instagram Prompt
    insta_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful Instagram post generator that can help users with their Instagram profiles."),
        ("human", "Create a post for following text for Instagram: {text}")
    ])
    
    # Initialize LLM
    llm_openai = ChatOpenAI(model_name="gpt-4o-mini", temperature=0.0)
    
    # Create Parser
    str_parser = StrOutputParser()
    
    # Assemble and invoke chain
    chain_insta = insta_prompt | llm_openai | str_parser
    results = chain_insta.invoke(text)
    
    return results

# Wrap as Runnable
insta_chain_runnable = RunnableLambda(insta_chain)
```

**🔧 Important Fix:**
The `isinstance(text, dict)` check handles the case where the input might be a string (from the sentiment flag) rather than a dictionary. This prevents the `TypeError: string indices must be integers, not 'str'` error.

---

### Stage 4: Conditional Orchestration

#### Create the Conditional Branch

```python
from langchain_core.runnables import RunnableBranch

conditional_chain = RunnableBranch(
    # If sentiment contains "positive", use Instagram
    (lambda x: "positive" in x, insta_chain_runnable),
    
    # Otherwise (negative), use LinkedIn
    linkedin_chain
)
```

**How it works:**
1. Lambda function checks if "positive" is in the sentiment string
2. If `True` → Instagram chain executes
3. If `False` → LinkedIn chain executes (default)

---

#### Assemble the Complete Pipeline

```python
final_orchestrator = (
    prompt_template |           # Format the review
    llm_structured_output |     # Analyze sentiment (returns Pydantic model)
    pydantic_json_lambda |      # Extract sentiment flag (returns "positive" or "Negative")
    conditional_chain           # Route to appropriate platform
)
```

---

### 🎬 Running the Conditional Chain

#### Test with Positive Review

```python
result = final_orchestrator.invoke({
    "input": "I am a die hard fan of Avengers"
})
print(result)
```

**Output (Instagram):**
```
🎬 Avengers fan here! 🦸‍♂️💥

If you're a die-hard Avengers fan like me, you know the feeling when the team 
assembles on screen. The epic battles, the character development, the emotional 
moments — it's pure cinema magic! ✨

Which Avenger is your favorite? Drop a comment! 👇

#Avengers #Marvel #MCU #Superhero #MovieLover #DisneyPlus
```

---

#### Test with Negative Review

```python
result = final_orchestrator.invoke({
    "input": "The movie was terrible and boring"
})
print(result)
```

**Output (LinkedIn):**
```
Reflecting on a recent film experience that fell short of expectations.

While I appreciate the effort that goes into filmmaking, this particular movie 
struggled with pacing and engagement. As professionals in creative industries, 
it's important to analyze what works and what doesn't.

Key observations:
• Pacing issues affected viewer engagement
• Story structure could have been more compelling
• Production value didn't compensate for narrative weaknesses

What are your thoughts on the importance of storytelling in modern cinema?

#FilmAnalysis #MediaCritique #Storytelling #ContentCreation
```

---

## 🎓 Advanced Patterns

### Pattern 1: Multi-Condition Branching

```python
advanced_branch = RunnableBranch(
    # Very positive → Instagram with emojis
    (lambda x: "positive" in x and "excellent" in x.lower(), 
     enthusiastic_instagram_chain),
    
    # Moderately positive → LinkedIn professional
    (lambda x: "positive" in x, 
     professional_linkedin_chain),
    
    # Very negative → Detailed analysis
    (lambda x: "negative" in x and "terrible" in x.lower(), 
     detailed_critique_chain),
    
    # Default → Neutral summary
    neutral_summary_chain
)
```

---

### Pattern 2: Condition with Context

```python
def sentiment_with_confidence(x):
    """Check sentiment and confidence level"""
    sentiment = x.get("sentiment", "")
    confidence = x.get("confidence", 0)
    
    return "positive" in sentiment and confidence > 0.8

conditional_chain = RunnableBranch(
    (sentiment_with_confidence, high_confidence_chain),
    default_chain
)
```

---

### Pattern 3: Nested Conditionals

```python
# First level: sentiment
sentiment_branch = RunnableBranch(
    (lambda x: "positive" in x, positive_branch),
    (lambda x: "negative" in x, negative_branch),
    neutral_branch
)

# Second level: platform choice (nested in positive_branch)
positive_branch = RunnableBranch(
    (lambda x: x.get("platform") == "instagram", instagram_chain),
    (lambda x: x.get("platform") == "linkedin", linkedin_chain),
    twitter_chain  # default
)
```

---

## 🔧 Troubleshooting

### Common Error: TypeError

**Error:**
```
TypeError: string indices must be integers, not 'str'
```

**Cause:**
Your chain is receiving a string when it expects a dictionary.

**Solution:**
Add type checking to your custom runnables:

```python
def safe_chain(text):
    # Handle both string and dict inputs
    if isinstance(text, dict):
        text = text.get("text", text)
    
    # Rest of your logic...
```

---

### Common Error: Condition Never Matches

**Problem:**
Default branch always executes, even when condition should match.

**Debug:**
Add logging to your condition:

```python
def debug_condition(x):
    result = "positive" in x
    print(f"Input: {x}, Condition result: {result}")
    return result

conditional_chain = RunnableBranch(
    (debug_condition, action),
    default_action
)
```

---

### Common Error: Wrong Data Type

**Problem:**
Condition expects string but receives Pydantic model.

**Solution:**
Always extract the data you need before the branch:

```python
# ❌ Wrong - passing Pydantic model to branch
chain = llm_structured_output | conditional_chain

# ✅ Right - extract string first
chain = llm_structured_output | pydantic_json_lambda | conditional_chain
```

---

## 💡 Key Takeaways

### Core Concepts

1. **RunnableBranch enables decision-making** in AI workflows
2. **Conditions are lambda functions** that return boolean values
3. **Structured outputs provide reliable routing** with Pydantic
4. **Type safety prevents runtime errors** - always validate inputs

### Decision-Making Patterns

| Pattern | Use Case | Example |
|---------|----------|---------|
| **Binary Branch** | Two choices | Positive/Negative routing |
| **Multi-Branch** | Multiple conditions | Sentiment levels (very positive, positive, neutral, negative) |
| **Nested Branch** | Complex logic | Sentiment → Platform → Format |
| **Context-Aware** | Dynamic decisions | Based on user preferences + content |

### Real-World Applications

🎯 **Content Routing**
- Route content to appropriate platforms based on sentiment
- Adjust tone based on audience analysis
- Select templates based on content type

📊 **Customer Support**
- Route tickets based on urgency/sentiment
- Escalate negative feedback automatically
- Personalize responses based on customer tier

🔍 **Data Processing**
- Apply different analysis pipelines based on data type
- Route to specialized models based on complexity
- Optimize processing based on content characteristics

---

## 🚀 What's Next?

Now that you've mastered conditional chains, explore:

- **Combining Parallel + Conditional** - Run multiple analyses, then route
- **Stateful Chains** - Remember previous decisions
- **Dynamic Branching** - Load conditions from configuration
- **Chain Monitoring** - Track which branches execute most often

---

## 📚 Additional Resources

- [LangChain Branching Documentation](https://python.langchain.com/docs/expression_language/how_to/routing)
- [Pydantic Models Guide](https://docs.pydantic.dev/latest/)
- [Structured Output Parsing](https://python.langchain.com/docs/modules/model_io/output_parsers/)

---

**Build intelligent, adaptive AI systems! 🧠✨**
