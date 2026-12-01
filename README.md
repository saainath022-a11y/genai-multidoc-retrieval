## Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex

### AIM:
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.

### PROBLEM STATEMENT:
Reading and comparing multiple research papers manually is time-consuming. Finding relevant information from different documents is also difficult. This project uses LlamaIndex to retrieve, summarize, and compare information from multiple research papers using an AI agent.
### DESIGN STEPS:

#### STEP 1: Download Research Papers
- Select three AI research papers.
- Download the papers as PDF files.

#### STEP 2: Create Document Tools
- Process PDFs using LlamaIndex.
- Create vector and summary tools.
- Combine all tools for the agent.

#### STEP 3: Build and Run the Agent
- Initialize the OpenAI model.
- Create a FunctionAgent.
- Summarize and compare the research papers.
- Display the generated answers.
### PROGRAM:
```python

# Research Paper Analysis using LlamaIndex

from helper import get_openai_api_key
import os
import requests
import nest_asyncio
from pathlib import Path

nest_asyncio.apply()
os.environ["OPENAI_API_KEY"] = get_openai_api_key()

# Research paper URLs
urls = [
    "https://arxiv.org/pdf/2210.03629",
    "https://arxiv.org/pdf/2302.04761",
    "https://arxiv.org/pdf/2005.11401"
]

papers = ["react.pdf", "toolformer.pdf", "rag.pdf"]
print("Name:Sairam V \nRegNo:212225230237")

# Download the papers
for url, paper in zip(urls, papers):
    if not os.path.exists(paper):
        print(f"Downloading {paper}...")
        response = requests.get(url)
        response.raise_for_status()

        with open(paper, "wb") as f:
            f.write(response.content)

    print(f"{paper} is ready.")

# Create tools for each document
from utils import get_doc_tools

paper_to_tools_dict = {}

for paper in papers:
    print(f"\nCreating tools for {paper}")

    vector_tool, summary_tool = get_doc_tools(
        paper, Path(paper).stem
    )

    paper_to_tools_dict[paper] = [vector_tool, summary_tool]

initial_tools = [
    tool
    for tool_list in paper_to_tools_dict.values()
    for tool in tool_list
]

# Initialize the language model
from llama_index.llms.openai import OpenAI

llm = OpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Create the research agent
from llama_index.core.agent.workflow import FunctionAgent

agent = FunctionAgent(
    tools=initial_tools,
    llm=llm,
    verbose=False
)
print("\nResearch Paper Agent is ready!")


# Analyze the research papers
async def analyze_papers():

    questions = [
        "Summarize DOC1. Explain its purpose, methodology, "
        "key innovations and findings.",

        "Summarize DOC2. Explain its purpose, methodology, "
        "key innovations and findings.",

        "Summarize DOC3. Explain its purpose, methodology, "
        "key innovations and findings.",

        "Compare DOC1, DOC2 and DOC3. Explain their "
        "similarities, differences, advantages and limitations."
    ]

    for question in questions:

        print("\n" + "=" * 65)
        print("\nQuestion:")
        print(question)

        response = await agent.run(question)

        print("\nAnswer:\n")
        print(response)

        print("\n" + "=" * 65)

    print("\nResearch paper analysis completed.")


# Run the analysis
await analyze_papers()


```
### OUTPUT:
<img width="1048" height="471" alt="image" src="https://github.com/user-attachments/assets/b674731f-be57-4495-9d19-0ada7f80d469" />
<img width="983" height="388" alt="image" src="https://github.com/user-attachments/assets/ec4452f2-238a-4f3b-9f09-84cc975546a1" />

### RESULT:
Thus, the multidocument retrieval agent was successfully implemented using LlamaIndex and OpenAI. It retrieves relevant information, summarizes individual research papers, and compares multiple documents based on their similarities and differences.
