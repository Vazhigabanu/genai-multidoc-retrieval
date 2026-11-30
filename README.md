## Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex

### AIM:
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.

### PROBLEM STATEMENT:
To develop an intelligent multidocument retrieval system that can read and process multiple research documents. The system uses LlamaIndex to retrieve relevant information from the documents and generate meaningful answers to user questions. It helps users understand information from multiple research papers quickly and efficiently.

### DESIGN STEPS:
### STEP 1: Install Required Libraries

Install the necessary Python libraries such as LlamaIndex, OpenAI and PyPDF to process research documents and build the retrieval system.

### STEP 2: Load Multiple Documents

Upload or load multiple research articles in PDF or text format. Use LlamaIndex to read and process the documents.

### STEP 3: Create Retrieval Agent

Create a vector index using the loaded documents. Configure the language model and query engine to retrieve relevant information and generate answers for user queries.

### PROGRAM:
```
from helper import get_openai_api_key
OPENAI_API_KEY = get_openai_api_key()
import nest_asyncio
nest_asyncio.apply()
urls = [
    "https://openreview.net/attachment?id=mu17VSX8q9&name=pdf",
    "https://openreview.net/attachment?id=9ydYaIe1Qj&name=pdf",
    "https://openreview.net/attachment?id=K83orsg2X9&name=pdf",
]

papers = [
    "28312_Reward_Redistribution_fo.pdf",
    "28435_The_Axiomatic_Value_of_R.pdf",
    "28445_The_Power_of_Power_Law_A.pdf",
]
from utils import get_doc_tools
from pathlib import Path

paper_to_tools_dict = {}
for paper in papers:
    print(f"Getting tools for paper: {paper}")
    vector_tool, summary_tool = get_doc_tools(paper, Path(paper).stem)
    paper_to_tools_dict[paper] = [vector_tool, summary_tool]
initial_tools = [t for paper in papers for t in paper_to_tools_dict[paper]]
from llama_index.llms.openai import OpenAI

llm = OpenAI(model="gpt-3.5-turbo")
len(initial_tools)
from llama_index.core.agent import FunctionCallingAgentWorker
from llama_index.core.agent import AgentRunner

agent_worker = FunctionCallingAgentWorker.from_tools(
    initial_tools, 
    llm=llm, 
    verbose=True
)
agent = AgentRunner(agent_worker)
response = agent.query(
    "What is midtraining in the context of large language model training?, "
    "What is the typical relationship between the sizes of pretraining, midtraining, and target datasets?"
)
)
response = agent.query("Give me a summary of  midtraining")
print(str(response))

response = agent.query("Give me a summary of  natural language data follow")
print(str(response))
```

### OUTPUT:

<img width="1042" height="452" alt="image" src="https://github.com/user-attachments/assets/2fc3e41e-42ea-4688-a9d9-ea734bd6ab8a" />

<img width="1040" height="423" alt="image" src="https://github.com/user-attachments/assets/a42186bb-ab59-4fb9-ad9d-2ca0f969c566" />

<img width="1032" height="253" alt="image" src="https://github.com/user-attachments/assets/aa8ff9ea-829f-4f44-83e4-5cbc3270d8a5" />

### RESULT:
RESULT:
The system successfully retrieves and synthesizes relevant information from multiple documents, providing concise and relevant answers to the user's query. Performance is evaluated based on the accuracy, relevance, and coherence of the responses.
